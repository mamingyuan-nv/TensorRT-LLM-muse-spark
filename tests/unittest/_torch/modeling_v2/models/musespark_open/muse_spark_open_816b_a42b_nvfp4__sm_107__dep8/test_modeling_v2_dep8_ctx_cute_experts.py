# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dep8 ctx lever ``ctx_cute_experts`` (GB300 sm103): the flat chain's expert call of a large prefill round on the
SM100-family CuTe DSL chain (``ops/moe/cute_experts_sm103``).

CPU (no GPU):

* the threshold is a pure function of the agreed dispatched rows and the EP size: at EP8 1,023 tokens per rank keep
  TRTLLM-Gen, 1,024 .. 8,192 engage; at EP4 the band starts at 2,048 (its measured crossover); a row count that is not a
  multiple of the EP size never engages;
* ``CtxCuteCall``: the alpha pair is ``[fc31_alpha | fc31_scale_c]`` copied into the layer's buffers, again only when
  the leaf's tensors change, and never recorded as current from inside a capture; one first-use line per layer and
  path; the 60-s counter line (CuTe / TRTLLM-Gen calls, fewest CuTe tokens per rank, most declined);
* ``Dep8MoE._d8_experts`` hands an engaged round to the call and returns its triple; every other round runs the
  TRTLLM-Gen runner;
* the layer refusal (construction facts: 32 / 64 local experts at EP8 / EP4, shapes, window, no CuTe call already) and
  the installer (sm103 only, compile once, a refused install changes nothing); the ctx-lever registration and its
  install line.

GPU (sm103):

* the downstream contract: CuTe chain -> ``finalize_c14`` (with and without ``finalize_skip``'s ``skip_unrouted``) is
  bit for bit TRTLLM-Gen [256, 0] -> the same, at the served shape (8,192 tokens per rank with 10.7 % unfilled receive
  slots, sanitized -1) and 1.27x hot under EP8, and the served shape under EP4: the same local slots, the same
  ``unrouted_rows`` (finalize_skip's "no local slot" predicate), the same stored rows and the same untouched rows;
* the lever builds under the engine's ``MetaInitMode``: every buffer it allocates is real, and the installed call is
  bit for bit the TRTLLM-Gen runner.
"""

from __future__ import annotations

import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    ctx_levers,
    dispatch,
    layers,
    moe,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    ctx_cute_experts as cute,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
    cute_experts_sm103 as sm103,
)

GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3), reason="the sm103 (GB300) chain"
)


# ------------------------------------------------------------------------------------------------------------- CPU


@pytest.mark.parametrize("ep,lo", [(8, 1024), (4, 2048)])
def test_the_band_is_the_measured_crossover_to_8192_tokens_per_rank(ep, lo):
    assert cute.min_tokens_per_rank(ep) == lo
    assert cute.MIN_TOKENS_PER_RANK_BY_EP[8] == cute.MIN_TOKENS_PER_RANK == 1024  # EP8 unchanged
    assert not cute.engaged(ep * (lo - 1), ep) and cute.engaged(ep * lo, ep)
    assert cute.engaged(ep * 8192, ep) and not cute.engaged(ep * 8193, ep)
    assert not cute.engaged(ep * 4096 + 1, ep) and not cute.engaged(0, ep)
    assert cute.tokens_per_rank(ep * 3000, ep) == 3000 and cute.tokens_per_rank(ep * 3000 + 1, ep) is None
    assert cute.MIN_TOKENS_PER_RANK * 8 <= cute.CROSSOVER_LOCAL_ROWS  # 8 local rows per token at top-8


def test_the_counter_line_names_its_ep_threshold():
    lines = []
    counter = cute.Counter(lines.append, clock=lambda: 61.0, threshold=cute.min_tokens_per_rank(4))
    counter.t0 = 0.0
    counter.add(False, 1500)
    assert "threshold 2048 tokens per rank" in lines[0] and "most tokens per rank 1500" in lines[0]


def test_the_counter_line(monkeypatch):
    now = [0.0]
    lines = []
    counter = cute.Counter(lines.append, clock=lambda: now[0])
    counter.add(True, 2048)
    counter.add(False, 512)
    counter.add(True, 1024)
    now[0] = 59.9
    counter.add(False, 256)
    assert lines == []
    now[0] = 60.0
    counter.add(True, 8000)
    assert len(lines) == 1
    assert "CuTe calls 3 (fewest tokens per rank 1024)" in lines[0] and "TRTLLM-Gen calls 2 (most tokens per rank 512)" in lines[0]
    counter.add(False, 300)
    now[0] = 121.0
    counter.add(False, 100)
    assert len(lines) == 2 and "CuTe calls 0 (fewest tokens per rank None)" in lines[1] and "TRTLLM-Gen calls 2" in lines[1]


def _backend(e=32, offset=96, **over):
    be = SimpleNamespace(
        num_slots=256, expert_size_per_partition=e, slot_start=offset,
        w3_w1_weight=torch.zeros(e, 8192, 2048, dtype=torch.uint8), w3_w1_weight_scale=torch.zeros(1),
        w2_weight=torch.zeros(e, 4096, 2048, dtype=torch.uint8), w2_weight_scale=torch.zeros(1),
        fc31_alpha=torch.arange(float(e)).reshape(e, 1), fc31_scale_c=(torch.arange(float(e)) + 100).reshape(e, 1),
        fc2_alpha=(torch.arange(float(e)) * 2).reshape(e, 1),
    )
    be.__dict__.update(over)
    return be


class _Op:
    def __init__(self):
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        return torch.zeros(3, 4), torch.full((args[0].shape[0] * 8,), -1, dtype=torch.int32)


def _call(be=None, ep=8, lines=None, layer=5, counter=None):
    lines = [] if lines is None else lines
    counter = counter or cute.Counter(lines.append, clock=lambda: 0.0)
    return cute.CtxCuteCall(be or _backend(), ep, _Op(), layer, counter, torch.device("cpu"), lines.append), lines


def test_the_call_copies_the_alpha_pair_once_per_tensor_set(monkeypatch):
    be = _backend()
    call, lines = _call(be)
    rows = 8 * 1024
    x = torch.zeros(rows, 2, dtype=torch.uint8)
    assert call.forms(rows) == sm103.ENTRY
    out = call(x, None, None, None, call.forms(rows))
    assert out[1] is None and out[0].shape == (3, 4)
    assert torch.equal(call.fc1_alpha, torch.cat((torch.arange(32.0), torch.arange(32.0) + 100)))
    assert torch.equal(call.fc2_alpha, torch.arange(32.0) * 2)
    op_args = call.op.calls[-1]
    assert op_args[8] is call.fc1_alpha and op_args[9] is call.fc2_alpha and op_args[10] == 96 and op_args[11] is call.sf_operand
    call.fc1_alpha.fill_(-1)  # a stale buffer: not recopied while the leaf's tensors are unchanged
    call(x, None, None, None, sm103.ENTRY)
    assert float(call.fc1_alpha[0]) == -1
    be.fc31_alpha.add_(1)  # the leaf's tensor changed (version): recopied
    call(x, None, None, None, sm103.ENTRY)
    assert float(call.fc1_alpha[1]) == 2.0
    monkeypatch.setattr(cute, "_capturing", lambda: True)
    be.fc2_alpha.mul_(3)
    call(x, None, None, None, sm103.ENTRY)  # copied (captured), but not recorded: the next eager call copies again
    assert call._key is not None and float(call.fc2_alpha[1]) == 6.0
    key = call._key
    monkeypatch.setattr(cute, "_capturing", lambda: False)
    call(x, None, None, None, sm103.ENTRY)
    assert call._key != key


def test_one_first_use_line_per_layer_and_path_and_the_counter(monkeypatch):
    lines = []
    counter = cute.Counter(lines.append, clock=lambda: 0.0)
    a, _ = _call(lines=lines, layer=3, counter=counter)
    b, _ = _call(lines=lines, layer=4, counter=counter)
    small, big = 8 * 512, 8 * 8000
    x = torch.zeros(big, 2, dtype=torch.uint8)
    for call in (a, b):
        assert call.forms(small) is None
        assert call.forms(small) is None
        call(x, None, None, None, call.forms(big))
        call(x, None, None, None, call.forms(big))
    trt = [line for line in lines if "TRTLLM-Gen (below the threshold 1024" in line]
    cu = [line for line in lines if f"first use: CuTe chain {sm103.ENTRY}" in line]
    assert len(trt) == 2 and len(cu) == 2
    assert "layer 3 first use" in trt[0] and "4096 dispatched rows (512 tokens per rank)" in trt[0]
    assert "64000 dispatched rows (8000 tokens per rank)" in cu[0]
    assert counter.cute == 4 and counter.trtllm == 4 and counter.cute_min_tpr == 8000 and counter.trtllm_max_tpr == 512
    monkeypatch.setattr(cute, "_capturing", lambda: True)
    c, _ = _call(lines=lines, layer=9, counter=counter)
    c(x, None, None, None, sm103.ENTRY)
    assert not any("layer 9" in line for line in lines)  # no first-use line from inside a capture
    assert c.calls == 0


class _Runner:
    def __init__(self):
        self.calls = []

    def __call__(self, op, arguments, x, sf, ids, scales, tactic):
        self.calls.append(x.shape[0])
        return ["trtllm"]


@pytest.mark.parametrize("tpr,engaged", [(256, False), (512, False), (1023, False), (1024, True), (3072, True), (8000, True)])
def test_the_chain_hands_an_engaged_round_to_the_call(monkeypatch, tpr, engaged):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        flat_moe,
    )

    runner = _Runner()
    monkeypatch.setattr(flat_moe, "expert_arguments", lambda backend: {})
    monkeypatch.setattr(moe, "run_experts", runner)
    call, _ = _call()
    m = object.__new__(moe.Dep8MoE)
    m.__dict__.update(experts=SimpleNamespace(backend=call.backend), _d8_cute=call, _d8_tactics=None)
    rows = 8 * tpr
    out = m._d8_experts(torch.zeros(rows, 2, dtype=torch.uint8), None, torch.zeros(rows, 8, dtype=torch.int32), None)
    if engaged:
        assert out[1] is None and len(call.op.calls) == 1 and runner.calls == []
    else:
        assert out == ["trtllm"] and call.op.calls == [] and runner.calls == [rows]


def _moe(be, hidden=4096, top_k=8, cute_call=None):
    return SimpleNamespace(experts=SimpleNamespace(backend=be), expert_hidden_size=hidden, top_k=top_k, _d8_cute=cute_call)


def test_the_layer_refusal_reads_construction_facts():
    assert cute.refusal(_moe(_backend()), 8) is None
    assert cute.refusal(_moe(_backend(e=64, offset=64)), 4) is None  # DEP4
    assert "expert hidden" in cute.refusal(_moe(_backend(), hidden=2048), 8)
    assert "local experts at EP 16" in cute.refusal(_moe(_backend(e=16, offset=32)), 16)
    assert "local experts at EP 4" in cute.refusal(_moe(_backend()), 4)  # 32 local is not EP4's window
    assert "FC1 weight" in cute.refusal(_moe(_backend(w3_w1_weight=None)), 8)
    assert "no fc2_alpha" in cute.refusal(_moe(_backend(fc2_alpha=None)), 8)
    assert "window" in cute.refusal(_moe(_backend(offset=17)), 8)
    assert "already has a CuTe expert call" in cute.refusal(_moe(_backend(), cute_call=object()), 8)


def _install_stubs(monkeypatch, capability=(10, 3)):
    prepared = []
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: capability)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *a: None)
    monkeypatch.setattr(dispatch, "agreed_install", lambda mapping, build, *a, **k: build())
    monkeypatch.setattr(sm103.cute_experts_sm103, "prepare", lambda device, e, off: prepared.append((str(device), e, off)),
                        raising=False)
    return prepared


def test_install_compiles_once_and_gives_every_layer_its_call(monkeypatch):
    prepared = _install_stubs(monkeypatch)
    moes = [(i, _moe(_backend())) for i in (1, 2, 60)]
    built = cute.install(moes, None, 8, lambda line: None, device=torch.device("cpu"))
    assert prepared == [("cpu", 32, 96)] and built["local_experts"] == 32
    assert all(isinstance(m._d8_cute, cute.CtxCuteCall) for _, m in moes)
    assert [m._d8_cute.layer for _, m in moes] == [1, 2, 60]
    assert len({id(m._d8_cute.counter) for _, m in moes}) == 1  # one counter per rank


def test_install_refuses_off_sm103_without_layers_and_on_a_refused_layer(monkeypatch):
    _install_stubs(monkeypatch, capability=(10, 7))
    m = _moe(_backend())
    with pytest.raises(ValueError, match="sm103 only"):
        cute.install([(1, m)], None, 8, lambda line: None, device=torch.device("cpu"))
    _install_stubs(monkeypatch)
    with pytest.raises(ValueError, match="no layer runs the flat MoE chain"):
        cute.install([], None, 8, lambda line: None, device=torch.device("cpu"))
    bad = _moe(_backend(offset=17))
    with pytest.raises(ValueError, match="cannot serve layer 2: window"):
        cute.install([(1, m), (2, bad)], None, 8, lambda line: None, device=torch.device("cpu"))
    assert m._d8_cute is None and bad._d8_cute is None  # refused: nothing changed


def test_the_ctx_lever_registration_and_install_line(monkeypatch):
    assert ctx_levers.LEVERS.index("ctx_cute_experts") < ctx_levers.LEVERS.index("finalize_c14")
    assert ctx_levers.requested({ctx_levers.ENV: "finalize_c14,ctx_cute_experts"}) == ("ctx_cute_experts", "finalize_c14")
    lines = []
    monkeypatch.setattr(ctx_levers.logger, "info", lambda msg, *a, **k: lines.append(msg))
    monkeypatch.setattr(ctx_levers, "install_ctx_cute_experts", lambda text_model: (60, 32))
    done = ctx_levers.construct_ctx_levers(object(), SimpleNamespace(), SimpleNamespace(paths=()),
                                           {ctx_levers.ENV: "ctx_cute_experts"})
    assert done == ("ctx_cute_experts",)
    line = next(text for text in lines if "ctx lever ctx_cute_experts: 60 flat-chain layers" in text)
    assert sm103.ENTRY in line and "1024..8192 tokens per rank" in line and "8236 local rows" in line


def test_the_ctx_lever_installs_on_the_flat_chain_layers_only(monkeypatch):
    seen = {}
    monkeypatch.setattr(layers, "_mapping", lambda model: SimpleNamespace(moe_ep_size=4))
    monkeypatch.setattr(cute, "install", lambda moes, mapping, ep, emit: seen.update(moes=moes, ep=ep) or
                        {"calls": [(m, None) for _, m in moes], "local_experts": 64})
    flat = object.__new__(moe.Dep8MoE)
    model = SimpleNamespace(layers=[SimpleNamespace(feed_forward=SimpleNamespace()), SimpleNamespace(feed_forward=flat)])
    assert ctx_levers.install_ctx_cute_experts(model) == (1, 64)
    assert seen["ep"] == 4 and seen["moes"] == [(1, flat)]


# ------------------------------------------------------------------------------------------------------------- GPU


def _cases(ep):
    sys.path.insert(0, str(pathlib.Path(__file__).parent / "ops" / "moe"))
    import _cute_cases as cc

    cc.PER, cc.EP = 256 // ep, ep
    return cc


_EX = {}


@pytest.fixture
def cases():
    """``_cute_cases`` at the test's EP; restored to EP8 after the test."""
    made = []

    def make(ep):
        cc = _cases(ep)
        made.append(cc)
        if ep not in _EX:
            _EX[ep] = cc.Experts(4096 + ep)
        return cc, _EX[ep]

    yield make
    for cc in made:
        cc.PER, cc.EP = 32, 8


def _leaf(ex, c, e, off):
    return SimpleNamespace(
        num_slots=256, expert_size_per_partition=e, slot_start=off, w3_w1_weight=ex.w1, w3_w1_weight_scale=ex.s1,
        w2_weight=ex.w2, w2_weight_scale=ex.s2, fc31_alpha=c["fc1_alpha"][:e].clone(), fc31_scale_c=c["fc1_alpha"][e:].clone(),
        fc2_alpha=c["fc2_alpha"].clone(),
    )


def _served(cc, ex, ep, hot, seed):
    """The served round: 8,192 tokens per rank dispatched, 10.7 % of the rows unfilled receive slots (sanitized -1)."""
    off = 96 if ep == 8 else 64
    c = cc.case(ex, 8192, off=off, seed=seed, hot=hot)
    rows = c["rows"]
    g = torch.Generator().manual_seed(seed)
    pad = torch.randperm(rows, generator=g)[: int(round(0.107 * rows))]
    c["ids"][pad.cuda()] = -1
    return c, off


@GPU
@pytest.mark.parametrize("skip", [False, True], ids=["finalize_c14", "finalize_c14+skip"])
@pytest.mark.parametrize("ep,hot", [(8, 1.0), (8, 1.27), (4, 1.0)], ids=["ep8-served", "ep8-hot", "ep4-served"])
def test_cute_then_finalize_is_bitwise_trtllm_then_finalize(cases, ep, hot, skip):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
        finalize_c14 as c14,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.finalize_bf16 import (  # noqa: E501
        kernel_for,
    )

    cc, ex = cases(ep)
    e = 256 // ep
    c, off = _served(cc, ex, ep, hot, seed=11 + ep + int(100 * hot))
    rows = c["rows"]
    call = cute.CtxCuteCall(_leaf(ex, c, e, off), ep, sm103.cute_experts_sm103, 7, cute.Counter(lambda line: None),
                            torch.device("cuda"), lambda line: None)
    forms = call.forms(rows)
    assert forms == sm103.ENTRY
    g2c, _, idxc = call(c["x"], c["x_sf"], c["ids"], c["wts"], forms)
    g2t, idxt = sm103.cute_experts_sm103.reference(c["x"], c["x_sf"], c["ids"], c["wts"], ex.w1, ex.s1, ex.w2, ex.s2,
                                                   c["fc1_alpha"], c["fc2_alpha"], off)
    torch.cuda.synchronize()
    # the same local slots, so finalize_skip's predicate sees the same rows
    lc, rc = cc.by_slot(g2c, idxc, rows)
    lt, rt = cc.by_slot(g2t, idxt, rows)
    assert torch.equal(lc, lt), "local slots differ"
    assert torch.equal(rc.view(torch.int16), rt.view(torch.int16)), "local rows differ"
    unrouted = c14.unrouted_rows(idxc, g2c.shape[0])
    assert torch.equal(unrouted, c14.unrouted_rows(idxt, g2t.shape[0]))
    assert int(unrouted.sum()) > 0
    kernel, warps = kernel_for(rows, True, False)
    gain = (0.1 * torch.randn(4096, device="cuda", generator=torch.Generator(device="cuda").manual_seed(5))).to(torch.bfloat16)
    outs = []
    for g2, idx in ((g2c, idxc), (g2t, idxt)):
        index = idx.reshape(rows, 8).contiguous()
        out = torch.full((rows, 4096), float("nan"), dtype=torch.bfloat16, device="cuda")
        assert c14.takes(g2, index.reshape(-1), c["wts"].reshape(-1), gain, out, kernel), "the C14 kernel must take it"
        c14.finalize_c14(g2, index, c["wts"], gain, 1e-6, out, kernel, warps, False, **({"skip_unrouted": True} if skip else {}))
        outs.append(out)
    torch.cuda.synchronize()
    assert torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16)), "the finalized rows differ"
    untouched = torch.isnan(outs[0].float()).all(dim=1)
    assert torch.equal(untouched, unrouted if skip else torch.zeros_like(unrouted))


@GPU
def test_the_lever_builds_under_meta_init_mode(cases, monkeypatch):
    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode

    cc, ex = cases(8)
    c = cc.case(ex, 1024, off=96, seed=21)
    monkeypatch.setattr(dispatch, "agreed_install", lambda mapping, build, *a, **k: build())
    moes = [(index, _moe(_leaf(ex, c, 32, 96))) for index in (1, 2)]
    lines = []
    with MetaInitMode():
        assert torch.empty(4, device="cuda").is_meta  # the mode is on: an unguarded allocation would be meta
        built = cute.install(moes, None, 8, lines.append)
    assert built["local_experts"] == 32
    for _, m in moes:
        for t in (m._d8_cute.fc1_alpha, m._d8_cute.fc2_alpha, m._d8_cute.sf_operand):
            assert not t.is_meta and t.data_ptr() != 0 and t.device.type == "cuda"
    call = moes[0][1]._d8_cute
    g2c, _, idxc = call(c["x"], c["x_sf"], c["ids"], c["wts"], call.forms(c["rows"]))
    g2t, idxt = sm103.cute_experts_sm103.reference(c["x"], c["x_sf"], c["ids"], c["wts"], ex.w1, ex.s1, ex.w2, ex.s2,
                                                   c["fc1_alpha"], c["fc2_alpha"], 96)
    torch.cuda.synchronize()
    lc, rc = cc.by_slot(g2c, idxc, c["rows"])
    lt, rt = cc.by_slot(g2t, idxt, c["rows"])
    assert torch.equal(lc, lt) and torch.equal(rc.view(torch.int16), rt.view(torch.int16))
    assert any("layer 1 first use: CuTe chain" in line for line in lines)


@GPU
@pytest.mark.parametrize("ep", [8, 4], ids=["ep8", "ep4"])
def test_the_chain_peak_device_memory_is_the_runners(cases, ep):
    """Main 11-14: the lever's extra device memory per ctx rank at the 8,192-token bucket. Both calls size their
    intermediates by the same rule (``getMaxPermutedPaddedCount``: 2,079 x 256 rows at EP8, 1,087 x 256 at EP4): the
    FP4 FC1 output, its block scales and the BF16 FC2 output. The CuTe call's transient peak may exceed the TRTLLM-Gen
    call's by at most 16 MiB (its moe_sort index arrays and the FP32 copy of the routing weights)."""
    cc, ex = cases(ep)
    e = 256 // ep
    c, off = _served(cc, ex, ep, 1.0, seed=41 + ep)
    call = cute.CtxCuteCall(_leaf(ex, c, e, off), ep, sm103.cute_experts_sm103, 7, cute.Counter(lambda line: None),
                            torch.device("cuda"), lambda line: None)

    def run_cute():
        return call(c["x"], c["x_sf"], c["ids"], c["wts"], call.entry)

    def run_trtllm():
        return sm103.cute_experts_sm103.reference(c["x"], c["x_sf"], c["ids"], c["wts"], ex.w1, ex.s1, ex.w2, ex.s2,
                                                  c["fc1_alpha"], c["fc2_alpha"], off)

    def peak(fn):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = fn()
        torch.cuda.synchronize()
        used = torch.cuda.max_memory_allocated() - base
        del out
        return used

    run_cute(), run_trtllm()  # compile / first-call allocations outside the measurement
    mib = 2.0 ** 20
    p_cute, p_trt = peak(run_cute), peak(run_trtllm)
    print(f"[ctx_cute_experts memory] EP{ep} 8,192 tokens per rank: CuTe call peak {p_cute / mib:.1f} MiB, TRTLLM-Gen "
          f"call peak {p_trt / mib:.1f} MiB, extra {(p_cute - p_trt) / mib:+.1f} MiB")
    assert p_cute <= p_trt + 16 * mib
