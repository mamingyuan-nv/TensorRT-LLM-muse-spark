# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The a2a_stack round protocol (``kernels.a2a_stack``) in the communication object and the flat chain, on CPU.

What is proven here without a GPU, a workspace or a second rank (the kernels are the lab's: the one-GPU entries
test, ``ops/comm/_a2a_stack_op_matrix.py`` and the S7c lab harness):

* the stack's envelope is a function of agreed facts only: the round's ``runtime_max_tokens_per_rank`` (20..256 at
  EP8: the dispatched rows in the sparse finalize band; 40..256 at EP4), the flat chain's NVFP4 payload widths,
  the absence of EPLB statistics / a rank mask, and a tile-32 tactic for the round's bucket; eight ranks with
  different local rows choose the same protocol;
* with the stack ahead of the v2 protocol, the stack takes its band, v2 the decode rounds below it, the stock
  kernels the rest; the BF16-expert layers' rows go to neither; the refusals of the band are not logged;
* a stack dispatch records the round (parity, rmax) and the protocol; the flat chain then asks the protocol for
  the experts and the finalize (``moe._round_experts``), never after a v2 or stock dispatch; the round's combine is
  the stack's and leaves the state idle; ``reset_state`` after a stack dispatch abandons it through the protocol;
* the host parity counter: round ``r`` takes LX copy ``r mod 2``;
* the installer refuses on any flat-chain layer (no tactics table, the large-finalize switch off, 64 local
  experts, biases, an odd number of layers, fine-grained sync) before installing on any, puts the stack ahead of
  v2 on the 60 flat-chain layers only, sizes one persistent buffer set over the band's tactics, keeps one region
  set per shared workspace, and is idempotent;
* the gen lever ``sm103_expert_stack`` on the served GB300 construction (no tactics table, v2 re-class only): the
  sm103 table on every flat layer through ``check_table``'s sm103 rule, then the stack with every round of the band
  20..256 on [128, 4] (a stack tile), engagement logged once, idempotent.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    comm as d8comm,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    moe as d8moe,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    a2a_decode,
    a2a_stack,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.a2a_stack import (  # noqa: E501
    transport as stack_transport,
)
from tensorrt_llm._torch.alltoall_watchdog import ActiveRankMaskSnapshot
from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

_HIDDEN = 4096


# --------------------------------------------------------------------------
# Stand-ins (the comm test's, trimmed)
# --------------------------------------------------------------------------


class _Coordinator:
    def capture_active_rank_mask(self, mask):
        return ActiveRankMaskSnapshot(active_rank_mask=None, committed_generation=None)

    def active_rank_mask_for_combine(self, snapshot, requested):
        return None

    def watch_collective(self, watchdog, phase, mask):
        pass


class _Lifecycle:
    def __init__(self):
        NVLinkOneSided._init_constants()
        self.metainfo = torch.zeros(64, dtype=torch.int64)
        self.metainfo[NVLinkOneSided.PAYLOAD_DATA_OFFSET_INDEX] = 4096
        self.coordinator = _Coordinator()

    def watchdog_for(self, comm):
        return None


def _builtin_comm(ep=8, rank=0, experts=256, workspace_state=None, chain=True):
    NVLinkOneSided._init_constants()
    comm = object.__new__(NVLinkOneSided)
    comm._d8_flat_chain_round = chain  # the flat chain sets it around its dispatch (moe.Dep8MoE._d8_chain)
    comm.mapping = Mapping(world_size=ep, rank=rank, tp_size=ep, moe_ep_size=ep, enable_attention_dp=True,
                           gpus_per_node=4)
    comm.ep_size, comm.ep_rank = ep, rank
    comm.num_experts, comm.top_k = experts, 8
    comm.max_num_tokens_per_rank = 8192
    comm.workspace_size_per_rank = 1 << 34
    comm.payload_in_workspace = False
    comm.use_low_precision_combine = False
    comm.can_use_cft_counted_writes = False
    comm.enable_eplb = False
    comm._force_cft = None
    comm.cft_max_batch_for_dispatch = comm.cft_max_batch_for_combine = None
    comm._rank_mask_enabled = False
    comm.invalid_token_expert_id = -1
    comm.mnnvl_mem = SimpleNamespace(mapped=True)
    comm._workspace_lifecycle = _Lifecycle()
    comm._workspace_state = workspace_state if workspace_state is not None else {
        "hidden_size": _HIDDEN, "dtype": torch.bfloat16, "combine_storage_layout": (_HIDDEN, 2),
        "combine_storage_offset": 1 << 33,
    }
    comm._dispatch_state = {"phase": "idle"}
    return comm


class _Tactics:
    """An expert-tactics table stand-in: tile 32 below ``big`` rows, tile 64 (not a stack tile) from there."""

    def __init__(self, big=10**9):
        self.big = big

    def tactic(self, rows):
        return [32, 236] if rows < self.big else [64, 7]


def _moe(tactics=None, large_finalize=True, bias=False):
    moe = d8moe.Dep8MoE.__new__(d8moe.Dep8MoE)
    torch.nn.Module.__init__(moe)
    moe._d8_tactics = tactics if tactics is not None else _Tactics()
    moe._large_finalize_sparse = large_finalize
    moe.expert_hidden_size = _HIDDEN
    moe.experts = SimpleNamespace(backend=SimpleNamespace(bias=bias))
    return moe


class _State:
    """A ``transport.StackState`` stand-in: the counter and the record of what the protocol asked of it."""

    def __init__(self, ep=8):
        self.ep = ep
        self.rounds = 0
        self.abandoned = 0
        self.buffers = {}

    next_parity = stack_transport.StackState.next_parity

    def abandon(self):
        self.abandoned += 1


class _RecordingStack(a2a_stack.StackProtocol):
    """The stack's choice with recording stand-in kernels."""

    def __init__(self, moe=None, ep=8):
        super().__init__(moe if moe is not None else _moe(), _State(ep), timeout_cycles=1, pdl=True)
        self.calls = []

    def dispatch(self, comm, token_selected_slots, payloads, runtime_max_tokens_per_rank, expert_id_payload_index):
        par = self.state.next_parity()
        comm._dispatch_state["d8_stack_round"] = (par, runtime_max_tokens_per_rank)
        self.calls.append(("dispatch", runtime_max_tokens_per_rank, par))
        recv = [torch.zeros((comm.ep_size, runtime_max_tokens_per_rank, p.shape[1]), dtype=p.dtype) for p in payloads]
        return recv, comm._check_dispatch_region(payloads, runtime_max_tokens_per_rank)

    def experts_and_finalize(self, comm, moe, x_fp4, x_sf, ids, scales):
        self.calls.append(("experts_and_finalize", tuple(x_fp4.shape), comm._dispatch_state["d8_stack_round"]))
        rows = x_fp4.shape[0]
        return torch.zeros((rows, _HIDDEN), dtype=torch.bfloat16)

    def combine(self, comm, final_hidden_states, local_num_tokens, runtime_max_tokens_per_rank, combine_payload_offset):
        self.calls.append(("combine", local_num_tokens, runtime_max_tokens_per_rank))
        return torch.zeros((local_num_tokens, final_hidden_states.shape[-1]), dtype=torch.bfloat16)


class _RecordingV2(a2a_decode.V2Protocol):
    def __init__(self):
        super().__init__(timeout_cycles=1, max_tokens=128, ll_row_bytes=8192)
        self.calls = []

    def dispatch(self, comm, token_selected_slots, payloads, runtime_max_tokens_per_rank, expert_id_payload_index):
        self.calls.append(("dispatch", runtime_max_tokens_per_rank))
        recv = [torch.zeros((comm.ep_size, runtime_max_tokens_per_rank, p.shape[1]), dtype=p.dtype) for p in payloads]
        return recv, comm._check_dispatch_region(payloads, runtime_max_tokens_per_rank)

    def combine(self, comm, final_hidden_states, local_num_tokens, runtime_max_tokens_per_rank, combine_payload_offset):
        self.calls.append(("combine", local_num_tokens))
        return torch.zeros((local_num_tokens, final_hidden_states.shape[-1]), dtype=final_hidden_states.dtype)


def _nvfp4_rows(tokens):
    return dict(
        hidden_states=torch.zeros((tokens, 2048), dtype=torch.uint8),
        hidden_states_sf=torch.zeros((tokens, 256), dtype=torch.uint8),
        token_selected_slots=torch.zeros((tokens, 8), dtype=torch.int32),
        token_final_scales=torch.zeros((tokens, 8), dtype=torch.bfloat16),
    )


def _bf16_rows(tokens):
    return dict(
        hidden_states=torch.zeros((tokens, 4096), dtype=torch.bfloat16),
        hidden_states_sf=None,
        token_selected_slots=torch.zeros((tokens, 8), dtype=torch.int32),
        token_final_scales=torch.zeros((tokens, 8), dtype=torch.bfloat16),
    )


def _payloads(rows):
    return d8comm._payloads(rows["hidden_states"], rows["hidden_states_sf"], rows["token_selected_slots"],
                            rows["token_final_scales"])


# --------------------------------------------------------------------------
# The envelope
# --------------------------------------------------------------------------


def test_the_band_starts_where_the_sparse_finalize_does():
    assert a2a_stack.SPARSE_MIN_ROWS == 160
    assert (a2a_stack.min_tokens(8), a2a_stack.min_tokens(4), a2a_stack.min_tokens(2)) == (20, 40, 80)
    assert stack_transport.MAX_TOKENS == 256 and stack_transport.COMBINE_SPLIT == 4
    assert stack_transport.TILES == (8, 16, 32, 128), "the tiles of expert_tactics' buckets 16, 64, 32, 128"


@pytest.mark.parametrize("rmax", [20, 21, 32, 64, 100, 128, 129, 160, 161, 200, 256])
def test_the_stack_takes_its_band_of_the_flat_chains_rows(rmax):
    stack = _RecordingStack()
    rows = _nvfp4_rows(3)
    assert stack.dispatch_refusal(_builtin_comm(), rmax, _payloads(rows), rows["token_selected_slots"], 2, {}) is None


@pytest.mark.parametrize("rmax", [0, 1, 8, 19, 257, 512, 8000])
def test_the_stack_refuses_other_round_sizes_as_expected(rmax):
    stack = _RecordingStack()
    rows = _nvfp4_rows(1)
    why = stack.dispatch_refusal(_builtin_comm(), rmax, _payloads(rows), rows["token_selected_slots"], 2, {})
    assert why == stack.EXPECTED == "rounds outside 20..256 tokens per rank"


def test_the_stack_refuses_the_bf16_rows_eplb_a_rank_mask_and_a_tile_that_is_not_32():
    stack = _RecordingStack()
    rows = _bf16_rows(4)
    payloads = d8comm._payloads(rows["hidden_states"], None, rows["token_selected_slots"], rows["token_final_scales"])
    assert "NVFP4 rows" in stack.dispatch_refusal(_builtin_comm(), 32, payloads, rows["token_selected_slots"], 1, {})
    rows = _nvfp4_rows(4)
    for kwargs in ({"eplb_local_stats": torch.zeros(1)}, {"active_rank_mask": torch.ones(8)}):
        assert "EPLB" in stack.dispatch_refusal(_builtin_comm(), 32, _payloads(rows), rows["token_selected_slots"], 2,
                                                kwargs)
    tiled = _RecordingStack(_moe(_Tactics(big=512)))
    assert tiled.dispatch_refusal(_builtin_comm(), 63, _payloads(rows), rows["token_selected_slots"], 2, {}) is None
    why = tiled.dispatch_refusal(_builtin_comm(), 64, _payloads(rows), rows["token_selected_slots"], 2, {})
    assert "tile 64" in why


def test_the_stack_refuses_a_round_the_flat_chain_did_not_issue():
    """The built-in forward (the chain declined the step) would run its own experts and never push: v2 or stock."""
    stack = _RecordingStack()
    rows = _nvfp4_rows(4)
    why = stack.dispatch_refusal(_builtin_comm(chain=False), 32, _payloads(rows), rows["token_selected_slots"], 2, {})
    assert "built-in MoE forward" in why
    comm = d8comm.Dep8NVLinkOneSided.adopt(_builtin_comm(chain=False))
    comm._d8_protocols = (stack, _RecordingV2())
    picked = comm._d8_round_protocol(rows["hidden_states"], rows["hidden_states_sf"], rows["token_selected_slots"],
                                     rows["token_final_scales"], [32] * 8, {})
    assert picked.name == "a2a_v2"


def test_the_flat_chain_marks_its_own_dispatch_and_clears_the_mark():
    import inspect

    source = inspect.getsource(d8moe.Dep8MoE._d8_chain)
    assert "comm._d8_flat_chain_round = True" in source and "comm._d8_flat_chain_round = False" in source
    assert source.index("comm._d8_flat_chain_round = True") < source.index("comm.dispatch(") < source.index(
        "comm._d8_flat_chain_round = False")


def test_the_choice_reads_agreed_facts_only():
    """Eight ranks with different local rows, the same all_rank_num_tokens: one choice per round size."""
    for art in ([32, 0, 7, 1, 19, 0, 5, 3], [20] * 8, [19, 1, 1, 1, 1, 1, 1, 1], [128, 1, 1, 1, 1, 1, 1, 1],
                [129, 1, 1, 1, 1, 1, 1, 1]):
        chosen = set()
        for rank in range(8):
            stack, v2 = _RecordingStack(), _RecordingV2()
            comm = d8comm.Dep8NVLinkOneSided.adopt(_builtin_comm(rank=rank))
            comm._d8_protocols = (stack, v2)
            rows = _nvfp4_rows(art[rank])
            picked = comm._d8_round_protocol(rows["hidden_states"], rows["hidden_states_sf"],
                                             rows["token_selected_slots"], rows["token_final_scales"], art, {})
            chosen.add(None if picked is None else picked.name)
        assert len(chosen) == 1, art


@pytest.mark.parametrize("rmax, expect", [(32, "a2a_stack"), (20, "a2a_stack"), (128, "a2a_stack"), (19, "a2a_v2"),
                                          (1, "a2a_v2"), (256, "a2a_stack"), (257, None)])
def test_the_stack_comes_first_then_v2_then_the_stock_kernels(rmax, expect, caplog):
    comm = d8comm.Dep8NVLinkOneSided.adopt(_builtin_comm())
    comm._d8_protocols = (_RecordingStack(), _RecordingV2())
    rows = _nvfp4_rows(3)
    picked = comm._d8_round_protocol(rows["hidden_states"], rows["hidden_states_sf"], rows["token_selected_slots"],
                                     rows["token_final_scales"], [rmax] + [1] * 7, {})
    assert (None if picked is None else picked.name) == expect
    assert "a2a_stack: stock kernels" not in caplog.text, "the band's refusals are expected, not logged"


def test_the_bf16_layers_rows_go_to_neither_protocol():
    comm = d8comm.Dep8NVLinkOneSided.adopt(_builtin_comm())
    comm._d8_protocols = (_RecordingStack(), _RecordingV2())
    rows = _bf16_rows(4)
    assert comm._d8_round_protocol(rows["hidden_states"], None, rows["token_selected_slots"],
                                   rows["token_final_scales"], [32] * 8, {}) is None


# --------------------------------------------------------------------------
# The round in the communication object and the flat chain
# --------------------------------------------------------------------------


def _adopted(*protocols):
    comm = d8comm.Dep8NVLinkOneSided.adopt(_builtin_comm())
    comm._d8_protocols = tuple(protocols)
    return comm


def test_a_stack_round_hands_the_experts_to_the_protocol_and_combines_on_it():
    stack, v2 = _RecordingStack(), _RecordingV2()
    comm = _adopted(stack, v2)
    rows = _nvfp4_rows(5)
    x, sf, ids, sc = comm.dispatch(all_rank_num_tokens=[32] * 8, **rows)
    assert comm._dispatch_state["d8_protocol"] is stack and comm._dispatch_state["d8_stack_round"] == (0, 32)
    fused = d8moe._round_experts(comm)
    assert fused is not None and fused.__self__ is stack
    payload = fused(comm, None, x, sf, ids, sc)
    out = comm.combine(payload)
    assert out.shape == (5, _HIDDEN)
    assert [c[0] for c in stack.calls] == ["dispatch", "experts_and_finalize", "combine"]
    assert stack.calls[1][1] == (8 * 32, 2048) and v2.calls == []
    assert comm._dispatch_state == {"phase": "idle"} and comm._d8_last_round == ("a2a_stack", "a2a_stack")
    assert d8moe._round_experts(comm) is None, "no round in flight"


def test_a_v2_or_stock_round_keeps_the_chains_own_experts(monkeypatch):
    stack, v2 = _RecordingStack(), _RecordingV2()
    comm = _adopted(stack, v2)
    comm.dispatch(all_rank_num_tokens=[8] * 8, **_nvfp4_rows(5))
    assert comm._dispatch_state["d8_protocol"] is v2 and d8moe._round_experts(comm) is None
    comm.combine(torch.zeros((8 * 8, _HIDDEN), dtype=torch.bfloat16))
    calls = []

    def builtin_dispatch(self, hidden_states, hidden_states_sf, token_selected_slots, token_final_scales,
                         all_rank_num_tokens, use_dp_padding=None, **kwargs):
        calls.append("stock")
        self._dispatch_state.update(phase="dispatched", runtime_max_tokens_per_rank=max(all_rank_num_tokens))
        return hidden_states, hidden_states_sf, token_selected_slots, token_final_scales

    monkeypatch.setattr(NVLinkOneSided, "dispatch", builtin_dispatch)
    comm.dispatch(all_rank_num_tokens=[257] * 8, **_nvfp4_rows(5))
    assert calls == ["stock"] and d8moe._round_experts(comm) is None
    assert stack.calls == []


def test_reset_state_abandons_a_stack_dispatch_through_its_transport(monkeypatch):
    monkeypatch.setattr(NVLinkOneSided, "reset_state", lambda self: setattr(self, "_dispatch_state", {"phase": "idle"}))
    stack = _RecordingStack()
    comm = _adopted(stack, _RecordingV2())
    comm.dispatch(all_rank_num_tokens=[32] * 8, **_nvfp4_rows(5))
    comm.reset_state()
    assert stack.state.abandoned == 1 and comm._dispatch_state == {"phase": "idle"}
    comm.reset_state()
    assert stack.state.abandoned == 1, "no round in flight: nothing to abandon"


def test_round_r_takes_lx_copy_r_mod_2():
    state = _State()
    assert [state.next_parity() for _ in range(6)] == [0, 1, 0, 1, 0, 1] and state.rounds == 6


# --------------------------------------------------------------------------
# The installer
# --------------------------------------------------------------------------


class _EightRanks:
    def __init__(self, contributions=None):
        self.contributions = contributions

    def tp_allgather(self, obj, small_payload=False):
        if self.contributions is None:
            return [obj] * 8
        return [obj if c is None else c for c in self.contributions]


def _shell(flat=60, experts=256, ep=8, **moe_kw):
    """62 layers: BF16 layer 0, ``flat`` flat-chain layers, BF16 layer 61 (and any rest as BF16), every
    communication already re-classed with the v2 protocol (a2a_decode ran), one shared workspace state."""
    state = {"hidden_size": _HIDDEN, "dtype": torch.bfloat16, "combine_storage_layout": (_HIDDEN, 2),
             "combine_storage_offset": 1 << 33}
    v2 = _RecordingV2()
    layers, comms = [], []
    for i in range(62):
        comm = d8comm.Dep8NVLinkOneSided.adopt(_builtin_comm(ep=ep, experts=experts, workspace_state=state))
        comm._d8_protocols = (v2,)
        comms.append(comm)
        if 1 <= i <= flat:
            moe = _moe(**moe_kw)
            moe.experts.comm = comm
            layers.append(SimpleNamespace(feed_forward=moe))
        else:
            layers.append(SimpleNamespace(feed_forward=SimpleNamespace(experts=SimpleNamespace(comm=comm))))
    text = SimpleNamespace(layers=layers)
    shell = SimpleNamespace(llm=SimpleNamespace(model=text), model_config=SimpleNamespace(mapping=comms[0].mapping))
    return shell, comms


@pytest.fixture
def install_env(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        flat_moe,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm._a2a import (  # noqa: E501
        library as a2a_library,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe._prerouted import (  # noqa: E501
        library as moe_library,
    )

    record = {"loads": [], "states": 0, "sizes": [], "fine": False}
    stack_lib = SimpleNamespace(digest="5tack0digest")

    def sizes(tile, act, rows, k, hidden, inter, experts, off, nloc, config):
        record["sizes"].append(rows)
        return (rows * 8 + 992, rows * 8 + 992, rows * 8 + 992, rows * 8 + 993, 95, rows, 10, rows * 2, 0, 0)

    moe_lib = SimpleNamespace(digest="m0e0digest00", fine_grained=lambda: record["fine"], sizes=sizes,
                              valid=lambda *a: (True, 236))

    def load_stack(mapping, key):
        record["loads"].append(key)
        return stack_lib

    def load_moe(mapping):
        record["loads"].append("moe_prerouted")
        return moe_lib

    class _FakeState:
        def __init__(self, comm, lib, buffers):
            record["states"] += 1
            self.buffers, self.lx_bytes, self.hy_bytes, self.rounds, self.ep = buffers, 1, 2, 0, comm.ep_size

    ranks = _EightRanks()
    monkeypatch.setattr(dispatch.Distributed, "get", staticmethod(lambda mapping: ranks))
    monkeypatch.setattr(a2a_library, "load_agreed", load_stack)
    monkeypatch.setattr(moe_library, "load_agreed", load_moe)
    monkeypatch.setattr(stack_transport, "StackState", _FakeState)
    def buffers(ep, need):
        record["need"] = list(need)
        return {"e2p": torch.zeros(1, dtype=torch.int32)}

    monkeypatch.setattr(a2a_stack, "_buffers", buffers)
    monkeypatch.setattr(flat_moe, "expert_arguments",
                        lambda backend: dict(act_type=0, intermediate_size=4096, num_experts=256, local_expert_offset=0,
                                             local_num_experts=32))
    monkeypatch.setattr("tensorrt_llm._torch.flashinfer_utils.get_env_enable_pdl", lambda: True)
    return record, ranks


def test_install_puts_the_stack_ahead_of_v2_on_the_flat_chain_layers_only(install_env):
    record, _ = install_env
    shell, comms = _shell()
    a2a_stack.install(shell, dispatch.plan_of("a2a_stack"))
    flat = comms[1:61]
    assert all(isinstance(c._d8_protocols[0], a2a_stack.StackProtocol) and len(c._d8_protocols) == 2 for c in flat)
    assert all(isinstance(c._d8_protocols[1], a2a_decode.V2Protocol) for c in flat)
    assert [type(p).__name__ for p in comms[0]._d8_protocols] == ["_RecordingV2"] == [
        type(p).__name__ for p in comms[61]._d8_protocols], "the BF16-expert layers keep the v2 protocol only"
    assert {id(c._d8_protocols[0].moe) for c in flat} == {id(layer.feed_forward) for layer in shell.llm.model.layers[1:61]}
    assert record["loads"] == ["a2a_stack", "moe_prerouted"] and record["states"] == 1
    assert sorted(set(record["sizes"])) == [8 * r for r in range(20, 257)], "one buffer set over the band's calls"
    assert flat[0]._d8_protocols[0].min_tokens == 20 and flat[0]._d8_protocols[0].pdl is True
    assert flat[0]._d8_protocols[0].max_tokens == 128, "gen lever a2a_verify_256 not named: the pre-K2 envelope"
    assert flat[0]._d8_protocols[0].EXPECTED == "rounds outside 20..128 tokens per rank"
    a2a_stack.install(shell, dispatch.plan_of("a2a_stack"))
    assert record["loads"] == ["a2a_stack", "moe_prerouted"] and record["states"] == 1, "idempotent"
    assert all(sum(isinstance(p, a2a_stack.StackProtocol) for p in c._d8_protocols) == 1 for c in flat)


@pytest.mark.parametrize(
    "shell_kw, why",
    [
        (dict(large_finalize=False), "large-finalize switch is off"),
        (dict(bias=True), "biases"),
        (dict(experts=512), "at most 32 local experts"),
        (dict(ep=4), "at most 32 local experts"),
        (dict(flat=59), "odd number of stack rounds"),
    ],
)
def test_install_refuses_before_installing_anywhere(install_env, shell_kw, why):
    record, _ = install_env
    shell, comms = _shell(**shell_kw)
    with pytest.raises(ValueError, match=why):
        a2a_stack.install(shell, dispatch.plan_of("a2a_stack"))
    assert record["loads"] == [] and not any(
        isinstance(p, a2a_stack.StackProtocol) for c in comms for p in c._d8_protocols)


def test_install_refuses_without_the_v2_protocol_or_the_tactics_table(install_env):
    shell, comms = _shell()
    comms[30]._d8_protocols = ()
    with pytest.raises(ValueError, match="layer 30: .*a2a_decode"):
        a2a_stack.install(shell, dispatch.plan_of("a2a_stack"))
    shell, comms = _shell()
    shell.llm.model.layers[7].feed_forward._d8_tactics = None
    with pytest.raises(ValueError, match="layer 7: .*expert_tactics"):
        a2a_stack.install(shell, dispatch.plan_of("a2a_stack"))


def test_install_refuses_on_every_rank_when_one_rank_refuses(install_env):
    record, ranks = install_env
    ranks.contributions = [None, None, "layer 3: the built-in large-finalize switch is off", None, None, None, None,
                           None]
    shell, comms = _shell()
    with pytest.raises(ValueError, match=r"on TP ranks \[2\] of 8"):
        a2a_stack.install(shell, dispatch.plan_of("a2a_stack"))
    assert record["loads"] == []


def test_install_refuses_under_fine_grained_sync(install_env):
    record, _ = install_env
    record["fine"] = True
    shell, comms = _shell()
    with pytest.raises(ValueError, match="fine-grained sync"):
        a2a_stack.install(shell, dispatch.plan_of("a2a_stack"))
    assert not any(isinstance(p, a2a_stack.StackProtocol) for c in comms for p in c._d8_protocols)


def test_install_with_the_gen_lever_a2a_verify_256_takes_rounds_up_to_256(install_env, monkeypatch):
    monkeypatch.setenv("MUSESPARK_OPEN_DEP8_GEN_LEVERS", "a2a_verify_256")
    shell, comms = _shell()
    a2a_stack.install(shell, dispatch.plan_of("a2a_stack"))
    stack = comms[1]._d8_protocols[0]
    assert isinstance(stack, a2a_stack.StackProtocol) and stack.max_tokens == 256
    assert stack.EXPECTED == "rounds outside 20..256 tokens per rank"


def test_gen_lever_sm103_expert_stack_on_the_served_gb300_construction(install_env, monkeypatch):
    """GEN r14g: the gen lever ``sm103_expert_stack`` through its real installers on the served GB300 construction,
    where the composition excludes ``expert_tactics`` and ``a2a_stack`` (modeling ``SM103_EXCLUDED_PATHS``): the 60
    flat-chain layers come without a tactics table, their communications with a2a_decode's v2 protocol. Every flat
    layer takes the sm103 table (``check_table``'s sm103 rule, against a runner that lists each bucket's entry at
    every dispatched row count of the bucket); the stack goes ahead of v2 with rounds up to 256 tokens per rank
    (``a2a_verify_256``); every round of the band 20..256 names [128, 4], a stack tile, so the persistent buffer set
    covers every call shape of the band; the engagement line is logged once; a second install is a no-op."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
        gen_levers,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        flat_moe,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.expert_tactics import (  # noqa: E501
        table,
    )
    from tensorrt_llm.logger import logger

    record, _ = install_env
    monkeypatch.setenv("MUSESPARK_OPEN_DEP8_GEN_LEVERS", "a2a_verify_256,sm103_expert_stack")
    monkeypatch.setattr(table, "device_sm", lambda: 103)
    call = dict(num_experts=256, local_num_experts=32, local_expert_offset=0, intermediate_size=4096,
                tune_max_num_tokens=8192, use_dp=True, routing_method_type=0, act_type=0)
    monkeypatch.setattr(flat_moe, "expert_arguments", lambda backend: dict(call))
    rule = table.bucket_rule(8, 8192, True)
    queried = []

    class _Runner:
        def get_valid_configs(self, top_k, hidden, intermediate, local_experts, rows):
            queried.append(rows)
            return [list(table.EXPERT_TACTICS_SM103[rule(rows)])]

    monkeypatch.setattr(table, "_runner", lambda arguments, top_k: SimpleNamespace(get_runner=_Runner))
    info = []
    monkeypatch.setattr(logger, "info", lambda msg, *args, **kwargs: info.append(str(msg)))
    shell, comms = _shell()
    flat = [layer.feed_forward for layer in shell.llm.model.layers[1:61]]
    for moe in flat:
        moe._d8_tactics = None  # sm103: expert_tactics is not in the composition
        moe.top_k = 8
    shell._plan = SimpleNamespace(paths=frozenset({"a2a_decode"}))

    assert gen_levers.install_sm103_expert_stack(shell) is True
    assert all(moe._d8_tactics.sm == 103 and moe._d8_tactics.table == table.EXPERT_TACTICS_SM103 for moe in flat)
    assert sorted(set(queried)) == list(range(1, 65537)), "check_table reads every row count 1..8 x 8192"
    assert all(isinstance(c._d8_protocols[0], a2a_stack.StackProtocol) for c in comms[1:61])
    assert all(isinstance(c._d8_protocols[1], a2a_decode.V2Protocol) for c in comms[1:61])
    assert [type(p).__name__ for p in comms[0]._d8_protocols] == ["_RecordingV2"]
    stack = comms[1]._d8_protocols[0]
    assert (stack.min_tokens, stack.max_tokens) == (20, 256)
    assert {a2a_stack.tactic_of(flat[0], 8 * r) for r in range(20, 257)} == {(128, 4)}
    assert sorted(set(record["sizes"])) == [8 * r for r in range(20, 257)], "a buffer set over every call of the band"
    assert sum("gen lever sm103_expert_stack: expert_tactics (sm103 table) + a2a_stack installed" in m for m in info) == 1
    assert any("dep8 expert_tactics installed" in m and "listed by the sm103 runner at every row count" in m for m in info)
    assert any("dep8 a2a_stack installed" in m for m in info)
    loads = list(record["loads"])
    assert gen_levers.install_sm103_expert_stack(shell) is False, "idempotent"
    assert record["loads"] == loads and all(sum(isinstance(p, a2a_stack.StackProtocol) for p in c._d8_protocols) == 1
                                            for c in comms[1:61])


# ---- stack16 (r24d 11-14): EP 9..16 on the token grid, the 16-local tactics table ------------------------------------


def test_stack16_the_token_grid_instantiation_follows_the_ep_size():
    assert [a2a_stack.token_grid_instantiation(ep) for ep in (1, 2, 4, 8)] == [(8, 32)] * 4
    assert [a2a_stack.token_grid_instantiation(ep) for ep in (9, 12, 16)] == [(16, 16)] * 3
    assert a2a_stack.min_tokens(16) == 10, "160 dispatched rows: the sparse finalize's band at EP16"


def test_stack16_install_takes_sixteen_ranks_of_sixteen_local_experts(install_env, monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        flat_moe,
    )

    record, ranks = install_env
    ranks.contributions = None
    monkeypatch.setattr(flat_moe, "expert_arguments",
                        lambda backend: dict(act_type=0, intermediate_size=4096, num_experts=256, local_expert_offset=0,
                                             local_num_experts=16))
    monkeypatch.setattr(_EightRanks, "tp_allgather", lambda self, obj, small_payload=False: [obj] * 16)
    shell, comms = _shell(ep=16)
    a2a_stack.install(shell, dispatch.plan_of("a2a_stack"))
    stack = comms[1]._d8_protocols[0]
    assert isinstance(stack, a2a_stack.StackProtocol) and stack.min_tokens == 10
    assert sorted(set(record["sizes"])) == [16 * r for r in range(10, 257)], "EP16 rows: 16 x tokens per rank"


@pytest.mark.parametrize("ep, experts", [(32, 256), (16, 512), (12, 256)])
def test_stack16_install_refuses_outside_the_two_instantiations(install_env, monkeypatch, ep, experts):
    monkeypatch.setattr(_EightRanks, "tp_allgather", lambda self, obj, small_payload=False: [obj] * ep)
    shell, _ = _shell(ep=ep, experts=experts)
    with pytest.raises(ValueError, match="16 over 9..16 ranks"):
        a2a_stack.install(shell, dispatch.plan_of("a2a_stack"))


def test_stack16_an_ep16_round_needs_the_token_grid():
    stack = _RecordingStack()
    rows = _nvfp4_rows(3)
    comm = _builtin_comm(ep=16)
    why = stack.dispatch_refusal(comm, 32, _payloads(rows), rows["token_selected_slots"], 2, {})
    assert why == "EP 16 needs the token-grid dispatch (gen lever a2a_dispatch_tok)"
    stack.token_grid = True
    assert stack.dispatch_refusal(comm, 32, _payloads(rows), rows["token_selected_slots"], 2, {}) is None
    eight = _RecordingStack()
    assert eight.dispatch_refusal(_builtin_comm(), 32, _payloads(rows), rows["token_selected_slots"], 2, {}) is None, (
        "EP8 keeps both grids")


def test_stack16_the_sm103_tactics_of_sixteen_local_experts():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.expert_tactics import (  # noqa: E501
        table,
    )

    args = dict(num_experts=256, tune_max_num_tokens=256, use_dp=True)
    l16 = table.ExpertTactics.for_call(dict(args, local_num_experts=16), sm=103)
    l32 = table.ExpertTactics.for_call(dict(args, local_num_experts=32), sm=103)
    assert l16.table == table.EXPERT_TACTICS_SM103_L16 and l32.table == table.EXPERT_TACTICS_SM103, (
        "the 32-local (DEP8) table is unchanged")
    assert table.ExpertTactics.for_call(dict(args, local_num_experts=16), sm=107).table == table.EXPERT_TACTICS
    stack_buckets = [b for b in l16.table if b >= 8 and b <= 256]
    assert all(l16.table[b][0] in stack_transport.TILES for b in stack_buckets), "the EP16 band's tiles are stack tiles"
