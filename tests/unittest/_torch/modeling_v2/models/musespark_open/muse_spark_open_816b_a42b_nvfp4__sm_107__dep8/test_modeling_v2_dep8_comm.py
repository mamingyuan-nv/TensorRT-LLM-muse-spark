# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 MoE communication re-class (``comm.Dep8NVLinkOneSided``) and its round protocols, on CPU.

What is proven here, without a GPU, a workspace or a second rank (the kernels themselves are the
lab's: ``ops/comm/_a2a_op_matrix.py`` and the S2b lab harness):

* the round's protocol is a function of agreed facts only -- the round's
  ``runtime_max_tokens_per_rank`` and the layer's payload widths and dtypes -- so eight ranks with
  different local row counts choose the same one; the v2 protocol takes 1..max_tokens tokens per rank (the
  library's 256; the recording stand-ins here model 128) with
  the flat chain's NVFP4 rows and refuses the BF16-expert layers' rows, larger rounds, EPLB and a
  rank mask;
* a protocol dispatch writes the built-in dispatch state (the keys the finalize-in-workspace path
  and the combine read) plus the protocol; its combine is the same protocol's; a stock dispatch's
  combine is the built-in one; the round leaves the state idle;
* ``reset_state`` after a protocol dispatch abandons it through the protocol (the epoch resync);
  after a stock dispatch or a completed round it does not;
* the combine after a v2 dispatch refuses a non-BF16 payload (the payload contract);
* the installer refuses on any layer before re-classing any, re-classes all 62 layers' objects,
  attaches one sync region per shared workspace, and is idempotent;
* ``a2a_context_combine``: after a stock dispatch of >= 129 tokens per rank whose BF16 payload is in
  the combine region, the persistent combine replaces the stock one; a staged payload, a smaller
  round or a v2 round keeps its own combine; its installer needs ``a2a_decode``'s re-class;
* the built-in methods the protocol path copies are the ones it was copied from (source pin).
"""

from __future__ import annotations

import ast
import hashlib
import inspect
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    comm as d8comm,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    a2a_context_combine,
    a2a_decode,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.a2a_decode import (  # noqa: E501
    transport,
)
from tensorrt_llm._torch.alltoall_watchdog import ActiveRankMaskSnapshot
from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.math_utils import pad_up

pytestmark = pytest.mark.cpu_only

#: sha256[:16] of the built-in methods' source the protocol path was copied from (image source).
_BUILTIN_SOURCES = {
    "dispatch": "99cf2ba997d57a21",
    "combine": "5ae51cbd0e97c26a",
    "reset_state": "88340ea8272fb64b",
    "_check_dispatch_region": "99b869d0b3460d64",
    "_reserve_combine_region": "f778e49ec2cdd02b",
    "get_combine_payload_tensor_in_workspace": "34e84c3717cb7a5b",
    "checkpoint_prepare": "3ef3c03facc80f0d",
}


def test_the_builtin_methods_the_protocol_path_copies_are_unchanged():
    """``_d8_protocol_dispatch`` / ``_d8_protocol_combine`` are the built-in bodies with the kernel
    call replaced; a change of the built-in source must be re-read into them, so it fails here."""
    path = inspect.getsourcefile(NVLinkOneSided)
    source = open(path, encoding="utf-8").read()
    lines = source.splitlines(keepends=True)
    found = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ClassDef) and node.name == "NVLinkOneSided":
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name in _BUILTIN_SOURCES:
                    text = "".join(lines[fn.lineno - 1 : fn.end_lineno])
                    found[fn.name] = hashlib.sha256(text.encode()).hexdigest()[:16]
    assert found == _BUILTIN_SOURCES


# --------------------------------------------------------------------------
# Stand-ins
# --------------------------------------------------------------------------

_PAYLOAD_BASE = 4096
_HIDDEN = 4096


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
        self.metainfo[NVLinkOneSided.PAYLOAD_DATA_OFFSET_INDEX] = _PAYLOAD_BASE
        self.coordinator = _Coordinator()

    def watchdog_for(self, comm):
        return None


def _builtin_comm(ep=8, rank=0, workspace_state=None):
    """A built-in ``NVLinkOneSided`` object with the attributes its host code reads, and no memory."""
    NVLinkOneSided._init_constants()
    comm = object.__new__(NVLinkOneSided)
    comm.mapping = Mapping(world_size=ep, rank=rank, tp_size=ep, moe_ep_size=ep, enable_attention_dp=True,
                           gpus_per_node=4)
    comm.ep_size, comm.ep_rank = ep, rank
    comm.num_experts, comm.top_k = 256, 8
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
        "hidden_size": _HIDDEN,
        "dtype": torch.bfloat16,
        "combine_storage_layout": (_HIDDEN, 2),
        "combine_storage_offset": 1 << 33,
    }
    comm._dispatch_state = {"phase": "idle"}
    return comm


class _RecordingProtocol(a2a_decode.V2Protocol):
    """The v2 protocol's choice with recording stand-in kernels (no library, no workspace)."""

    def __init__(self):
        super().__init__(timeout_cycles=1, max_tokens=128, ll_row_bytes=8192)
        self.calls = []

    def dispatch(self, comm, token_selected_slots, payloads, runtime_max_tokens_per_rank, expert_id_payload_index):
        self.calls.append(("dispatch", runtime_max_tokens_per_rank, expert_id_payload_index, len(payloads)))
        recv = [torch.zeros((comm.ep_size, runtime_max_tokens_per_rank, p.shape[1]), dtype=p.dtype) for p in payloads]
        return recv, comm._check_dispatch_region(payloads, runtime_max_tokens_per_rank)

    def combine(self, comm, final_hidden_states, local_num_tokens, runtime_max_tokens_per_rank, combine_payload_offset):
        self.calls.append(("combine", tuple(final_hidden_states.shape), local_num_tokens, combine_payload_offset))
        return torch.zeros((local_num_tokens, final_hidden_states.shape[-1]), dtype=final_hidden_states.dtype)

    def abandon(self, comm):
        self.calls.append(("abandon",))


def _nvfp4_rows(tokens):
    """The flat chain's four dispatch payloads: NVFP4 rows, block scales, top-8 ids, BF16 scales."""
    return dict(
        hidden_states=torch.zeros((tokens, 2048), dtype=torch.uint8),
        hidden_states_sf=torch.zeros((tokens, 256), dtype=torch.uint8),
        token_selected_slots=torch.zeros((tokens, 8), dtype=torch.int32),
        token_final_scales=torch.zeros((tokens, 8), dtype=torch.bfloat16),
    )


def _bf16_rows(tokens):
    """The BF16-expert layers' payloads: BF16 rows of 4,096, ids, BF16 scales (8,240 B > 4,096)."""
    return dict(
        hidden_states=torch.zeros((tokens, 4096), dtype=torch.bfloat16),
        hidden_states_sf=None,
        token_selected_slots=torch.zeros((tokens, 8), dtype=torch.int32),
        token_final_scales=torch.zeros((tokens, 8), dtype=torch.bfloat16),
    )


@pytest.fixture
def stock(monkeypatch):
    """The built-in dispatch / combine, recorded (they would need the workspace)."""
    calls = []

    def builtin_dispatch(self, hidden_states, hidden_states_sf, token_selected_slots, token_final_scales,
                         all_rank_num_tokens, use_dp_padding=None, **kwargs):
        calls.append(("dispatch", max(all_rank_num_tokens)))
        self._dispatch_state["runtime_max_tokens_per_rank"] = max(all_rank_num_tokens)
        self._dispatch_state["local_num_tokens"] = token_selected_slots.size(0)
        self._dispatch_state["combine_payload_offset"] = self._workspace_state.get("combine_storage_offset")
        self._dispatch_state["active_rank_mask_snapshot"] = ActiveRankMaskSnapshot(
            active_rank_mask=None, committed_generation=None
        )
        self._dispatch_state["phase"] = "dispatched"
        return hidden_states, hidden_states_sf, token_selected_slots, token_final_scales

    def builtin_combine(self, final_hidden_states, **kwargs):
        calls.append(("combine", tuple(final_hidden_states.shape)))
        self.reset_state()
        return final_hidden_states

    monkeypatch.setattr(NVLinkOneSided, "dispatch", builtin_dispatch)
    monkeypatch.setattr(NVLinkOneSided, "combine", builtin_combine)
    return calls


def _adopted(protocol, **kw):
    comm = d8comm.Dep8NVLinkOneSided.adopt(_builtin_comm(**kw))
    comm._d8_protocols = (protocol,)
    return comm


# --------------------------------------------------------------------------
# The v2 protocol's envelope
# --------------------------------------------------------------------------


@pytest.mark.parametrize("rmax", [1, 2, 31, 32, 64, 128])
def test_v2_takes_decode_sized_rounds_of_the_flat_chains_rows(rmax):
    protocol = _RecordingProtocol()
    rows = _nvfp4_rows(min(rmax, 3))
    payloads = d8comm._payloads(rows["hidden_states"], rows["hidden_states_sf"], rows["token_selected_slots"],
                                rows["token_final_scales"])
    assert sum(p.shape[1] * p.element_size() for p in payloads) == 2352
    assert protocol.dispatch_refusal(_builtin_comm(), rmax, payloads, rows["token_selected_slots"], 2, {}) is None


@pytest.mark.parametrize("rmax", [0, 129, 512, 1792, 8000])
def test_v2_refuses_other_round_sizes(rmax):
    protocol = _RecordingProtocol()
    rows = _nvfp4_rows(1)
    payloads = list(rows.values())
    why = protocol.dispatch_refusal(_builtin_comm(), rmax, payloads, rows["token_selected_slots"], 2, {})
    assert why == "rounds outside 1..128 tokens per rank" == protocol.EXPECTED


def test_v2_refuses_the_bf16_expert_layers_rows_eplb_and_a_rank_mask():
    protocol = _RecordingProtocol()
    rows = _bf16_rows(4)
    payloads = d8comm._payloads(rows["hidden_states"], None, rows["token_selected_slots"], rows["token_final_scales"])
    why = protocol.dispatch_refusal(_builtin_comm(), 32, payloads, rows["token_selected_slots"], 1, {})
    assert why is not None and "exceeds the LL row" in why and "8240" in why
    rows = _nvfp4_rows(4)
    payloads = list(rows.values())
    for kwargs in ({"eplb_local_stats": torch.zeros(1)}, {"active_rank_mask": torch.ones(8)}):
        assert "EPLB" in protocol.dispatch_refusal(_builtin_comm(), 32, payloads, rows["token_selected_slots"], 2, kwargs)
    ids64 = rows["token_selected_slots"].long()
    payloads64 = [rows["hidden_states"], rows["hidden_states_sf"], ids64, rows["token_final_scales"]]
    assert "int32" in protocol.dispatch_refusal(_builtin_comm(), 32, payloads64, ids64, 2, {})


def test_the_wide_rows_lever_takes_the_bf16_expert_layers_rows_on_the_fence_dispatch():
    """gen lever a2a_bf16_rows: the 8,240 B rows are taken (fence dispatch), the flat chain's 2,352 B stay LL."""
    protocol = a2a_decode.V2Protocol(timeout_cycles=1, max_tokens=256, ll_row_bytes=8192, wide_rows=True)
    rows = _bf16_rows(4)
    bf16 = d8comm._payloads(rows["hidden_states"], None, rows["token_selected_slots"], rows["token_final_scales"])
    assert protocol.dispatch_refusal(_builtin_comm(), 192, bf16, rows["token_selected_slots"], 1, {}) is None
    assert protocol.uses_ll(bf16) is False
    rows = _nvfp4_rows(4)
    nvfp4 = list(rows.values())
    assert protocol.dispatch_refusal(_builtin_comm(), 192, nvfp4, rows["token_selected_slots"], 2, {}) is None
    assert protocol.uses_ll(nvfp4) is True
    # the envelope and the other refusals are unchanged
    assert protocol.dispatch_refusal(_builtin_comm(), 257, bf16, bf16[1], 1, {}) == protocol.EXPECTED
    assert "EPLB" in protocol.dispatch_refusal(_builtin_comm(), 32, bf16, bf16[1], 1, {"eplb_local_stats": torch.zeros(1)})
    # without the lever: refused, as before
    assert a2a_decode.V2Protocol(1, 256, 8192).dispatch_refusal(_builtin_comm(), 32, bf16, bf16[1], 1, {}) is not None


def test_the_choice_reads_agreed_facts_only():
    """Eight ranks with different local rows (0..31), the same all_rank_num_tokens: one choice."""
    art = [32, 0, 7, 1, 19, 0, 5, 3]
    protocol = _RecordingProtocol()
    choices = set()
    for rank, local in enumerate(art):
        comm = _adopted(protocol, rank=rank)
        rows = _nvfp4_rows(local)
        choice = comm._d8_round_protocol(rows["hidden_states"], rows["hidden_states_sf"], rows["token_selected_slots"],
                                         rows["token_final_scales"], art, {})
        choices.add(choice is protocol)
    assert choices == {True}
    art = [200] + [32] * 7
    for rank in range(8):
        comm = _adopted(protocol, rank=rank)
        rows = _nvfp4_rows(art[rank])
        assert comm._d8_round_protocol(rows["hidden_states"], rows["hidden_states_sf"], rows["token_selected_slots"],
                                       rows["token_final_scales"], art, {}) is None


# --------------------------------------------------------------------------
# The round: dispatch, combine, state
# --------------------------------------------------------------------------


def test_a_protocol_round_writes_the_builtin_state_and_combines_on_the_same_protocol(stock):
    protocol = _RecordingProtocol()
    comm = _adopted(protocol)
    rows = _nvfp4_rows(5)
    out = comm.dispatch(all_rank_num_tokens=[5, 32, 1, 1, 1, 1, 1, 1], use_dp_padding=False, **rows)
    assert stock == [] and protocol.calls[0] == ("dispatch", 32, 2, 4)
    state = comm._dispatch_state
    end = pad_up(_PAYLOAD_BASE, 128)
    for width in (2048, 256, 32, 16):
        end = pad_up(end + 8 * 32 * width, 128)
    assert state["phase"] == "dispatched" and state["d8_protocol"] is protocol
    assert state["runtime_max_tokens_per_rank"] == 32 and state["local_num_tokens"] == 5
    assert state["dispatch_payload_end"] == end and state["combine_payload_offset"] == 1 << 33
    assert state["eplb_gathered_stats"] is None
    assert isinstance(state["active_rank_mask_snapshot"], ActiveRankMaskSnapshot)
    assert [tuple(t.shape) for t in out] == [(256, 2048), (256, 256), (256, 8), (256, 8)]
    payload = torch.zeros((8 * 32, _HIDDEN), dtype=torch.bfloat16)
    combined = comm.combine(payload, all_rank_max_num_tokens=32)
    assert protocol.calls[1] == ("combine", (8, 32, _HIDDEN), 5, 1 << 33)
    assert tuple(combined.shape) == (5, _HIDDEN)
    assert comm._dispatch_state == {"phase": "idle"} and stock == []
    assert comm._d8_last_round == ("a2a_v2", "a2a_v2") and comm._d8_round_counts == {("a2a_v2", "a2a_v2"): 1}
    comm.reset_state()
    assert [c[0] for c in protocol.calls] == ["dispatch", "combine"]


def test_a_stock_round_is_the_builtin_dispatch_and_combine(stock):
    protocol = _RecordingProtocol()
    comm = _adopted(protocol)
    rows = _nvfp4_rows(129)
    comm.dispatch(all_rank_num_tokens=[129] * 8, **rows)
    comm.combine(torch.zeros((8 * 129, _HIDDEN), dtype=torch.bfloat16))
    assert stock == [("dispatch", 129), ("combine", (8 * 129, _HIDDEN))]
    assert protocol.calls == [] and comm._d8_last_round == ("stock", "stock")
    rows = _bf16_rows(3)
    comm.dispatch(all_rank_num_tokens=[3] * 8, **rows)
    comm.combine(torch.zeros((8 * 3, _HIDDEN), dtype=torch.bfloat16))
    assert stock[-2] == ("dispatch", 3) and protocol.calls == []


def test_reset_state_abandons_a_protocol_dispatch_only(stock):
    protocol = _RecordingProtocol()
    comm = _adopted(protocol)
    comm.dispatch(all_rank_num_tokens=[4] * 8, **_nvfp4_rows(4))
    comm.reset_state()
    assert protocol.calls[-1] == ("abandon",) and comm._dispatch_state == {"phase": "idle"}
    comm.dispatch(all_rank_num_tokens=[4] * 8, **_nvfp4_rows(4))
    with pytest.raises(RuntimeError, match="dispatch called twice"):
        comm.dispatch(all_rank_num_tokens=[4] * 8, **_nvfp4_rows(4))
    comm.reset_state()
    assert [c[0] for c in protocol.calls].count("abandon") == 2
    comm.dispatch(all_rank_num_tokens=[200] * 8, **_nvfp4_rows(200))
    comm.reset_state()
    assert [c[0] for c in protocol.calls].count("abandon") == 2


def test_the_combine_after_a_v2_dispatch_takes_bf16_payloads_only():
    """The v2 dispatch took the round, so the stock combine cannot run it: a payload of another dtype
    is an error (the finalize-in-workspace chain writes BF16), raised before any kernel."""
    comm = _adopted(a2a_decode.V2Protocol(1, 128, 8192))
    comm._workspace_state[transport.SYNC_KEY] = {"sync": None, "topk_offsets": (0, 0)}
    with pytest.raises(RuntimeError, match="BF16 payload"):
        comm._d8_protocols[0].combine(comm, torch.zeros((8, 4, _HIDDEN), dtype=torch.float16), 4, 4, 0)


def test_checkpointing_is_refused_with_a_protocol_installed():
    comm = _adopted(_RecordingProtocol())
    with pytest.raises(RuntimeError, match="checkpointing"):
        comm.checkpoint_prepare()


def test_adopt_takes_only_the_builtin_class():
    class Other(NVLinkOneSided):
        pass

    with pytest.raises(TypeError):
        d8comm.Dep8NVLinkOneSided.adopt(object.__new__(Other))
    comm = d8comm.Dep8NVLinkOneSided.adopt(_builtin_comm())
    assert d8comm.Dep8NVLinkOneSided.adopt(comm) is comm and type(comm) is d8comm.Dep8NVLinkOneSided


# --------------------------------------------------------------------------
# Install
# --------------------------------------------------------------------------


class _EightRanks:
    def __init__(self, contributions=None):
        self.contributions = contributions

    def tp_allgather(self, obj, small_payload=False):
        if self.contributions is None:
            return [obj] * 8
        return [obj if c is None else c for c in self.contributions]


def _shell(layers=62):
    state = {"hidden_size": _HIDDEN, "dtype": torch.bfloat16, "combine_storage_layout": (_HIDDEN, 2),
             "combine_storage_offset": 1 << 33}
    comms = [_builtin_comm(workspace_state=state) for _ in range(layers)]
    text = SimpleNamespace(
        layers=[SimpleNamespace(feed_forward=SimpleNamespace(experts=SimpleNamespace(comm=c))) for c in comms]
    )
    mapping = comms[0].mapping
    return SimpleNamespace(llm=SimpleNamespace(model=text), model_config=SimpleNamespace(mapping=mapping)), comms


@pytest.fixture
def install_env(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm._a2a import (  # noqa: E501
        library,
    )

    record = {"load": 0, "attach": []}
    lib = SimpleNamespace(max_ep=64, max_tokens=128, ll_row_bytes=8192, digest="d1g3st")

    def load_agreed(mapping, key):
        assert key == "a2a_v2"
        record["load"] += 1
        return lib

    def attach(comm, v2):
        record["attach"].append(id(comm._workspace_state))
        return comm._workspace_state.setdefault(transport.SYNC_KEY, {"bytes": 9_000_000, "sync": None})

    ranks = _EightRanks()
    monkeypatch.setattr(dispatch.Distributed, "get", staticmethod(lambda mapping: ranks))
    monkeypatch.setattr(library, "load_agreed", load_agreed)
    monkeypatch.setattr(transport, "attach", attach)
    return record, ranks


def test_install_reclasses_every_layer_with_one_sync_region_per_workspace(install_env):
    record, _ = install_env
    shell, comms = _shell()
    a2a_decode.install(shell, dispatch.plan_of("a2a_decode"))
    assert all(type(c) is d8comm.Dep8NVLinkOneSided for c in comms)
    protocol = comms[0]._d8_protocols[0]
    assert isinstance(protocol, a2a_decode.V2Protocol) and all(c._d8_protocols == (protocol,) for c in comms)
    assert (protocol.max_tokens, protocol.ll_row_bytes) == (128, 8192)
    assert record["load"] == 1 and len(record["attach"]) == 62 and len(set(record["attach"])) == 1
    a2a_decode.install(shell, dispatch.plan_of("a2a_decode"))
    assert record["load"] == 1 and len(record["attach"]) == 62, "the second install is a no-op"


@pytest.mark.parametrize(
    "attr, value, why",
    [
        ("can_use_cft_counted_writes", True, "CFT counted writes"),
        ("_rank_mask_enabled", True, "rank mask"),
        ("enable_eplb", True, "EPLB statistics"),
        ("top_k", 6, "top_k 6"),
        ("use_low_precision_combine", True, "low-precision combine"),
    ],
)
def test_install_refuses_on_any_layer_before_reclassing_any(install_env, attr, value, why):
    record, _ = install_env
    shell, comms = _shell()
    setattr(comms[61], attr, value)
    with pytest.raises(ValueError, match=f"layer 61: .*{why}"):
        a2a_decode.install(shell, dispatch.plan_of("a2a_decode"))
    assert all(type(c) is NVLinkOneSided for c in comms) and record["load"] == 0


def test_install_refuses_on_every_rank_when_one_rank_refuses(install_env):
    record, ranks = install_env
    ranks.contributions = [None, None, None, None, None, "layer 7: CFT counted writes", None, None]
    shell, comms = _shell()
    with pytest.raises(ValueError, match=r"on TP ranks \[5\] of 8"):
        a2a_decode.install(shell, dispatch.plan_of("a2a_decode"))
    assert all(type(c) is NVLinkOneSided for c in comms) and record["load"] == 0


def test_a_non_bf16_combine_payload_is_refused_at_install(install_env):
    shell, comms = _shell()
    comms[0]._workspace_state["dtype"] = torch.float16
    with pytest.raises(ValueError, match="not BF16 rows"):
        a2a_decode.install(shell, dispatch.plan_of("a2a_decode"))


def test_the_shipped_protocol_settings_and_spin_budget(monkeypatch):
    assert (transport.DISPATCH_LL, transport.COMBINE_SPLIT, transport.MAX_TOKENS) == (True, 4, 256)
    monkeypatch.delenv("TRTLLM_MOE_A2A_TIMEOUT_SEC", raising=False)
    monkeypatch.delenv("TRTLLM_MOE_A2A_WARMUP_TIMEOUT_SEC", raising=False)
    assert transport.timeout_cycles() == 1800 * 2_000_000_000
    monkeypatch.setenv("TRTLLM_MOE_A2A_WARMUP_TIMEOUT_SEC", "60")
    assert transport.timeout_cycles() == 300 * 2_000_000_000


# --------------------------------------------------------------------------
# a2a_context_combine
# --------------------------------------------------------------------------


class _RecordingCtx(a2a_context_combine.CtxCombine):
    def __init__(self):
        super().__init__(timeout_cycles=1, pdl=True)
        self.calls = []

    def combine(self, comm, final_hidden_states, local_num_tokens, runtime_max_tokens_per_rank, combine_payload_offset):
        self.calls.append((local_num_tokens, runtime_max_tokens_per_rank, combine_payload_offset))
        return torch.zeros((local_num_tokens, final_hidden_states.shape[-1]), dtype=torch.bfloat16)


def _ctx_comm(protocol, ctx, rmax):
    """An adopted communication whose workspace row 0 is a host buffer holding the combine region."""
    comm = _adopted(protocol)
    comm._d8_combines = (ctx,)
    region_bytes = 8 * rmax * _HIDDEN * 2
    comm.workspace = torch.zeros((8, 4096 + region_bytes), dtype=torch.uint8)
    comm._workspace_state["combine_storage_offset"] = 4096
    return comm


def _stock_dispatch_into_region(comm, rmax):
    """A stock dispatch (recorded), then the finalize's payload view of the combine region."""
    comm.dispatch(all_rank_num_tokens=[rmax] * 8, **_nvfp4_rows(rmax))
    comm._dispatch_state["combine_payload_offset"] = 4096
    row = comm.workspace[comm.ep_rank]
    return row[4096 : 4096 + 8 * rmax * _HIDDEN * 2].view(torch.bfloat16).view(8 * rmax, _HIDDEN)


@pytest.mark.parametrize("rmax", [129, 256, 1792])
def test_the_persistent_combine_takes_a_large_round_whose_payload_is_in_the_workspace(stock, rmax):
    protocol, ctx = _RecordingProtocol(), _RecordingCtx()
    comm = _ctx_comm(protocol, ctx, rmax)
    payload = _stock_dispatch_into_region(comm, rmax)
    out = comm.combine(payload, all_rank_max_num_tokens=rmax)
    assert ctx.calls == [(rmax, rmax, 4096)] and tuple(out.shape) == (rmax, _HIDDEN)
    assert stock == [("dispatch", rmax)], "the dispatch is the stock one, the combine is not"
    assert comm._dispatch_state == {"phase": "idle"} and comm._d8_last_round == ("stock", "a2a_ctx")


def test_a_staged_payload_keeps_the_stock_combine(stock):
    protocol, ctx = _RecordingProtocol(), _RecordingCtx()
    comm = _ctx_comm(protocol, ctx, 129)
    _stock_dispatch_into_region(comm, 129)
    staged = torch.zeros((8 * 129, _HIDDEN), dtype=torch.bfloat16)
    comm.combine(staged)
    assert ctx.calls == [] and stock[-1] == ("combine", (8 * 129, _HIDDEN))
    assert comm._d8_last_round == ("stock", "stock")


def test_decode_sized_rounds_never_reach_the_persistent_combine(stock):
    protocol, ctx = _RecordingProtocol(), _RecordingCtx()
    comm = _adopted(protocol)
    comm._d8_combines = (ctx,)
    comm.dispatch(all_rank_num_tokens=[128] * 8, **_nvfp4_rows(128))
    comm.combine(torch.zeros((8 * 128, _HIDDEN), dtype=torch.bfloat16))
    assert ctx.calls == [] and comm._d8_last_round == ("a2a_v2", "a2a_v2")
    assert ctx.combine_refusal(comm, torch.zeros(1), 128) == ctx.EXPECTED


def test_the_context_combine_install_needs_the_a2a_decode_reclass(install_env, monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm._a2a import (  # noqa: E501
        library,
    )

    record, _ = install_env
    loads = []
    v2_load = library.load_agreed

    def load_agreed(mapping, key):
        loads.append(key)
        return v2_load(mapping, "a2a_v2") if key == "a2a_v2" else SimpleNamespace(max_ep=64, digest="c7x")

    monkeypatch.setattr(library, "load_agreed", load_agreed)
    monkeypatch.setattr(a2a_context_combine, "word_offsets", lambda comm: (0, 64, 128, 192))
    shell, comms = _shell()
    with pytest.raises(ValueError, match="not the a2a_decode re-class"):
        a2a_context_combine.install(shell, dispatch.plan_of("a2a_context_combine"))
    assert loads == []
    a2a_decode.install(shell, dispatch.plan_of("a2a_context_combine"))
    a2a_context_combine.install(shell, dispatch.plan_of("a2a_context_combine"))
    kernel = comms[0]._d8_combines[0]
    assert isinstance(kernel, a2a_context_combine.CtxCombine) and kernel.min_tokens == 129
    assert all(c._d8_combines == (kernel,) for c in comms)
    assert comms[0]._workspace_state[a2a_context_combine.OFFSETS_KEY] == (0, 64, 128, 192)
    a2a_context_combine.install(shell, dispatch.plan_of("a2a_context_combine"))
    assert loads == ["a2a_v2", "a2a_ctx"], "each library loads once; the second install is a no-op"


def test_install_caps_the_v2_envelope_at_128_unless_the_gen_lever_is_named(install_env, monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm._a2a import (  # noqa: E501
        library,
    )

    lib = SimpleNamespace(max_ep=64, max_tokens=256, ll_row_bytes=8192, digest="d1g3st")
    monkeypatch.setattr(library, "load_agreed", lambda mapping, key: lib)
    shell, comms = _shell()
    a2a_decode.install(shell, dispatch.plan_of("a2a_decode"))
    assert comms[0]._d8_protocols[0].max_tokens == 128
    monkeypatch.setenv("MUSESPARK_OPEN_DEP8_GEN_LEVERS", "a2a_verify_256")
    shell, comms = _shell()
    a2a_decode.install(shell, dispatch.plan_of("a2a_decode"))
    assert comms[0]._d8_protocols[0].max_tokens == 256


def test_install_gives_the_protocol_wide_rows_only_when_the_gen_lever_is_named(install_env, monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm._a2a import (  # noqa: E501
        library,
    )

    lib = SimpleNamespace(max_ep=64, max_tokens=256, ll_row_bytes=8192, digest="d1g3st")
    monkeypatch.setattr(library, "load_agreed", lambda mapping, key: lib)
    monkeypatch.setenv("MUSESPARK_OPEN_DEP8_GEN_LEVERS", "a2a_verify_256")
    shell, comms = _shell()
    a2a_decode.install(shell, dispatch.plan_of("a2a_decode"))
    assert comms[0]._d8_protocols[0].wide_rows is False
    monkeypatch.setenv("MUSESPARK_OPEN_DEP8_GEN_LEVERS", "a2a_verify_256,a2a_bf16_rows")
    shell, comms = _shell()
    a2a_decode.install(shell, dispatch.plan_of("a2a_decode"))
    assert comms[0]._d8_protocols[0].wide_rows is True
