# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""global_verify_split_kv: the DFlash verify-step decode FMHA of the 16 global layers on multi_request_split_kv.

* the plain case and every decline reason of ``VerifyCall.decline`` (host reads only);
* the stand-in: a plain call launches the kernel once and returns None, any other call (and a second one) runs
  the real FMHA with the same arguments; the swap is undone on exit, also on an exception;
* ``LayerVerify.takes`` / ``around``: pure decode steps of ``MIN_REQUESTS`` (6) or more sequences only; the census counts;
* the kernel at 16 KV heads against an fp64 reference on the call's E4M3 Q (8, 3 and 1 rows per request,
  ragged lengths, pages in random order): rel-L2 within 3 %, every row finite, deterministic run to run.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.global_verify_split_kv import (  # noqa: E501
    attention as verify,
)

G, H, D, PAGE = 16, 128, 64, 32


def _pool_and_tables(lens, seed=0):
    g = torch.Generator().manual_seed(seed)
    pages = [math.ceil(L / PAGE) for L in lens]
    n = sum(pages)
    pool = (torch.randn((2 * n, G, PAGE, D), generator=g) * 1.0).to(torch.float8_e4m3fn).cuda()
    perm = torch.randperm(n, generator=g)
    tables = torch.zeros((len(lens), 2, max(pages)), dtype=torch.int32)
    o = 0
    for b, p in enumerate(pages):
        ids = perm[o:o + p]
        o += p
        tables[b, 0, :p] = 2 * ids
        tables[b, 1, :p] = 2 * ids + 1
    return pool, tables.cuda(), torch.tensor(lens, dtype=torch.int32, device="cuda")


def _plain_kwargs(lens=(40, 70, 33), rows=8):
    pool, tables, seq = _pool_and_tables(list(lens))
    b = len(lens)
    q = (torch.randn((b * rows, H, D), device="cuda") * 2.5).to(torch.float8_e4m3fn)
    out = torch.empty((b * rows, H, D), dtype=torch.bfloat16, device="cuda")
    one = torch.tensor([0.125, 0.125 * 1.4426950408889634], dtype=torch.float32, device="cuda")
    return dict(
        query=q, kv_cache=(pool, pool), workspace_buffer=torch.empty(1, device="cuda"), block_tables=tables,
        seq_lens=seq, max_seq_len=max(lens), bmm1_scale=one, bmm2_scale=torch.ones(1, device="cuda"),
        window_left=-1, out=out, sinks=None, kv_layout="HND", enable_pdl=False, backend="trtllm-gen",
        q_len_per_req=rows, max_q_len=None, cum_seq_lens_q=None, kv_cache_sf=None, uses_shared_paged_kv_idx=False,
        bmm1_scale_log2=one.narrow(0, 1, 1), multi_ctas_kv_counter_buffer=None,
    )


def test_the_plain_case_and_every_decline():
    call = verify.VerifyCall()
    kw = _plain_kwargs()
    assert call.decline(kw) is None
    cases = {
        "other FMHA arguments": dict(extra=1),
        "a window": dict(window_left=2047),
        "attention sinks": dict(sinks=[torch.zeros(1)]),
        "another KV layout": dict(kv_layout="NHD"),
        "another backend": dict(backend="xqa"),
        "ragged query lengths": dict(max_q_len=8),
        "another query length": dict(q_len_per_req=9),
        "shared K/V page ids": dict(uses_shared_paged_kv_idx=True),
        "another query": dict(query=kw["query"].to(torch.bfloat16)),
        "no fp32 device FMHA scales": dict(bmm1_scale=0.125),
        "not one K/V pool": dict(kv_cache=(kw["kv_cache"][0], kw["kv_cache"][0].clone())),
        "another cache view": dict(kv_cache=(kw["kv_cache"][0][:, :8],) * 2),
        "another block table": dict(block_tables=kw["block_tables"][:, :1]),
    }
    for reason, change in cases.items():
        assert call.decline({**kw, **change}) == reason, reason
    one = _plain_kwargs(lens=(40,))
    assert call.decline(one) == "another batch"


class _Real:
    def __init__(self):
        self.calls = []
        self.decode = SimpleNamespace(trtllm_batch_decode_with_kv_cache=self.fmha)

    def fmha(self, *args, **kwargs):
        self.calls.append(kwargs.get("window_left"))
        return "real"


def test_the_stand_in_launches_once_and_falls_back_otherwise(monkeypatch):
    fi_gen = verify._fi_gen()
    real = _Real()
    monkeypatch.setattr(fi_gen, "flashinfer", real)
    launched = []
    monkeypatch.setattr(verify._mr, "multi_request_split_kv", lambda *a, **k: launched.append(a[0].shape))
    call = verify.VerifyCall()
    kw = _plain_kwargs()
    with verify.intercepting(call):
        assert fi_gen.flashinfer is not real
        assert fi_gen.flashinfer.decode.trtllm_batch_decode_with_kv_cache(**kw) is None
        assert fi_gen.flashinfer.decode.trtllm_batch_decode_with_kv_cache(**kw) == "real"
        if hasattr(fi_gen, "_decode_launch_groups"):
            assert fi_gen._decode_launch_groups(4, 8, 32, 32, -1) is None
    assert fi_gen.flashinfer is real and launched == [(24, H * D)] and real.calls == [-1]
    assert call.launched and call.fallback == "a second call"
    other = verify.VerifyCall()
    with pytest.raises(RuntimeError):
        with verify.intercepting(other):
            assert fi_gen.flashinfer.decode.trtllm_batch_decode_with_kv_cache(**{**kw, "window_left": 7}) == "real"
            raise RuntimeError("inside")
    assert fi_gen.flashinfer is real and other.fallback == "a window" and not other.launched


def test_the_layer_takes_pure_decode_steps_of_six_or_more_sequences(monkeypatch):
    layer = verify.LayerVerify()
    md = lambda ctx, seqs, beam=1: SimpleNamespace(num_contexts=ctx, num_seqs=seqs, beam_width=beam)  # noqa: E731
    assert verify.MIN_REQUESTS == 6 and layer.takes(md(0, 6)) and layer.takes(md(0, 32))
    assert not layer.takes(md(1, 32)) and not layer.takes(md(0, 5)) and not layer.takes(md(0, 32, beam=2))
    census = verify.VerifyCensus(every=10**9)
    monkeypatch.setattr(verify, "CENSUS", census)
    fi_gen = verify._fi_gen()
    real = _Real()
    monkeypatch.setattr(fi_gen, "flashinfer", real)
    armed = []

    class _Lib:
        d8_call, d8_runs = None, 0

    lib = _Lib()
    monkeypatch.setattr(verify, "arm_verify", lambda backend: armed.append(backend) or lib)
    attention = SimpleNamespace(attn="backend")
    with layer.around(attention, md(1, 32)):
        assert lib.d8_call is None
    with layer.around(attention, md(0, 8)):
        assert isinstance(lib.d8_call, verify.VerifyCall)
    assert lib.d8_call is None and armed == ["backend"]
    assert (census.calls, census.launched, census.not_called) == (1, 0, 0)
    assert census.fallbacks == {"the armed verify library did not run": 1}
    assert "engaged_frac=0.0000" in census.line("test")


def test_the_armed_manager_selects_the_verify_library_only_while_it_holds_a_call():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_gen_fmha.library import (  # noqa: E501
        Dep8FmhaManager,
    )

    manager = Dep8FmhaManager.__new__(Dep8FmhaManager)
    manager.d8_lib = None
    lib = SimpleNamespace(d8_call=None)
    manager.d8_verify_lib = lib
    lib.d8_call = verify.VerifyCall()
    assert manager.select(None, None, None, None, None, None) is lib
    cls = verify.verify_fmha_class()
    assert cls._is_supported(object.__new__(cls)) is False
    assert issubclass(cls, verify._flashinfer_gen_fmha_class())


def _reference(kw, rows):
    """fp64 attention of every row with the call's E4M3 Q: row t of request b attends keys j <= L_b - M + t."""
    pool, tables, seq, q = kw["kv_cache"][0], kw["block_tables"], kw["seq_lens"], kw["query"]
    out = torch.empty((q.shape[0], H * D), dtype=torch.float64, device="cuda")
    for b, L in enumerate(seq.tolist()):
        p = math.ceil(L / PAGE)
        K = pool[tables[b, 0, :p].long()].to(torch.float64).permute(1, 0, 2, 3).reshape(G, p * PAGE, D)[:, :L]
        V = pool[tables[b, 1, :p].long()].to(torch.float64).permute(1, 0, 2, 3).reshape(G, p * PAGE, D)[:, :L]
        Q = q[b * rows:(b + 1) * rows].to(torch.float64).view(rows, G, 8, D)
        S = torch.einsum("tgqd,gjd->tgqj", Q, K) * 0.125
        for t in range(rows):
            S[t, ..., L - rows + t + 1:] = -float("inf")
        out[b * rows:(b + 1) * rows] = torch.einsum("tgqj,gjd->tgqd", torch.softmax(S, -1), V).reshape(rows, H * D)
    return out


@pytest.mark.parametrize("rows", [8, 3, 1])
def test_the_kernel_at_16_kv_heads_matches_an_fp64_reference(rows):
    kw = _plain_kwargs(lens=(1000, 3077, 64, 5000), rows=rows)
    call = verify.VerifyCall()
    assert call.decline(kw) is None
    call.launch(kw)
    first = kw["out"].clone()
    call.launch(kw)
    torch.cuda.synchronize()
    assert torch.equal(first, kw["out"]), "deterministic"
    got = first.view(first.shape[0], -1).to(torch.float64)
    assert torch.isfinite(got).all()
    ref = _reference(kw, rows)
    rel = float((got - ref).norm() / ref.norm())
    assert rel < 0.03, rel


def test_the_ring_depth_is_the_devices_and_configure_moves_only_sm107(monkeypatch):
    """sm103 takes the colleague's sm103 depths (20 one-term, 16 two-term), sm107 16 / 16 unless ``configure``
    sets its one-term ring; any other GPU is refused. Host only (the capability is stood in)."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention import (  # noqa: E501
        multi_request_split_kv as mr,
    )

    capability = {}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability["cc"])
    try:
        capability["cc"] = (10, 3)
        assert (mr.ring_stages(0, 1), mr.ring_stages(0, 2)) == (20, 16)
        capability["cc"] = (10, 7)
        assert (mr.ring_stages(0, 1), mr.ring_stages(0, 2)) == (16, 16)
        mr.configure(sm107_stages=24)
        assert mr.ring_stages(0, 1) == 24
        capability["cc"] = (10, 3)
        assert mr.ring_stages(0, 1) == 20
        mr.configure()
        capability["cc"] = (10, 7)
        assert mr.ring_stages(0, 1) == 16
        capability["cc"] = (10, 0)
        with pytest.raises(ValueError, match="no ring depth for sm100"):
            mr.ring_stages(0, 1)
    finally:
        mr.configure()
