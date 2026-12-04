# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 ctx lever ``ctx_prep_fold``: off unless named; on GB300 the fold op against ``preattn_prep_vec`` + the real
context preprocess (``thop.trtllm_gen_context_preprocess``) on a real FP8 paged KV cache, byte for byte."""

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (
    ctx_levers,
)

H, KVH, D, PAGE = 128, 16, 64, 32


def _gb300():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


def test_named_only():
    assert "ctx_prep_fold" in ctx_levers.LEVERS
    assert ctx_levers.requested({}) == ()
    assert ctx_levers.requested({ctx_levers.ENV: "prep_vec,prep_gate_inplace,ctx_prep_fold"})[-1] == "ctx_prep_fold"


class _Stop(Exception):
    pass


def _capture(C, P, window, scale):
    """One context forward of the TRTLLM backend on a real FP8 cache, stopped right after its context preprocess:
    (keep-alive objects, the preprocess arguments, its outputs, the pool tensor, the pool before the call)."""
    import tensorrt_llm
    from tensorrt_llm._torch.attention.backends.fmha import flashinfer_trtllm_gen as fig
    from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs, PredefinedAttentionMask
    from tensorrt_llm._torch.attention.backends.utils import create_attention, get_attention_backend
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
    from tensorrt_llm._utils import torch_dtype_to_binding
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    total = P + C
    pages = -(-total // PAGE)
    mgr = KVCacheManager(KvCacheConfig(max_tokens=(pages + 1) * PAGE),
                         tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF, num_layers=1, num_kv_heads=KVH,
                         head_dim=D, tokens_per_block=PAGE, max_seq_len=(pages + 1) * PAGE, max_batch_size=1,
                         mapping=Mapping(world_size=1, tp_size=1, rank=0),
                         dtype=torch_dtype_to_binding(torch.float8_e4m3fn))
    mgr.add_dummy_requests([0], [total])
    buf = mgr.get_buffers(0, kv_layout="HND")
    buf.view(torch.uint8).copy_(torch.randint(0, 120, buf.shape, dtype=torch.uint8, device=buf.device))
    attn = create_attention("TRTLLM", layer_idx=0, num_heads=H, head_dim=D, num_kv_heads=KVH,
                            quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8), q_scaling=1.0,
                            pos_embd_params=None)
    attn.kv_scale_orig_quant.fill_(scale)
    attn.kv_scale_quant_orig.fill_(1.0 / scale)
    md = get_attention_backend("TRTLLM").Metadata(
        num_contexts=1, kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[P]),
        seq_lens=torch.tensor([C], dtype=torch.int), max_num_requests=1, max_num_tokens=C, kv_cache_manager=mgr,
        request_ids=[0], prompt_lens=[C], kv_layout="HND")
    md.prepare()
    qkv = torch.zeros(C, (H + 2 * KVH) * D, dtype=torch.bfloat16, device="cuda")
    fwd = AttentionForwardArgs(attention_mask=PredefinedAttentionMask.CAUSAL,
                               attention_window_size=window if window else None)
    calls = []
    real = fig.thop

    class Capture:
        def __getattr__(self, name):
            return getattr(real, name)

        def trtllm_gen_context_preprocess(self, *args):
            out = real.trtllm_gen_context_preprocess(*args)
            torch.cuda.synchronize()
            calls.append((list(args), out))
            raise _Stop()

    fig.thop = Capture()
    try:
        before = buf.clone()
        try:
            attn.forward(qkv, None, None, md, forward_args=fwd)
        except _Stop:
            pass
    finally:
        fig.thop = real
    torch.cuda.synchronize()
    args, out = calls[0]
    args[1] = torch.empty_like(args[1])
    return (mgr, attn, md, qkv), args, out, buf, before


@pytest.mark.skipif(not _gb300(), reason="GB300 (sm103) only")
@pytest.mark.parametrize("C,P,window,rope", [(8192, 100000, 0, False), (8191, 12345, 2048, True), (777, 33, 2048, True),
                                             (33, 4000, 0, False)])
def test_fold_bitwise_vs_prep_and_preprocess(C, P, window, rope):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.ctx_prep_fold.op import (
        ctx_prep_fold,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention.preattn_prep_vec import (
        preattn_prep_vec,
    )
    from tensorrt_llm.bindings.internal import thop

    keep, args, out, buf, before = _capture(C, P, window, 0.37)
    g = torch.Generator(device="cuda").manual_seed(C + P)
    raw = (torch.randn(C, 2 * (H + KVH) * D, device="cuda", generator=g) *
           torch.logspace(-2, 1, C, device="cuda")[:, None]).to(torch.bfloat16)
    cos_sin = (torch.rand(P + C + 8, 2, 32, device="cuda", generator=g) * 2 - 1).float().contiguous() if rope else None
    pos = torch.arange(P, P + C, device="cuda", dtype=torch.int32) if rope else None
    eps, q_scale = 1e-5, 43.7840518911 / 8.0
    for _ in range(2):
        buf.copy_(before)
        torch.cuda.synchronize()
        operand, _gate = preattn_prep_vec(raw, cos_sin, pos, H, KVH, eps, q_scale, False, gate_inplace=True)
        args[0] = operand
        o = thop.trtllm_gen_context_preprocess(*args)
        torch.cuda.synchronize()
    ref_pool = buf.clone()
    ref = (o[0].view(torch.uint8).flatten()[: C * H * D].clone(), o[4].clone(), o[5].clone(), o[7].clone(), o[8].clone())
    q8 = torch.empty(C, H, D, dtype=torch.float8_e4m3fn, device="cuda")
    bmm1, bmm2 = torch.empty(2, device="cuda"), torch.empty(1, device="cuda")
    cuq, cukv = torch.empty(2, dtype=torch.int32, device="cuda"), torch.empty(2, dtype=torch.int32, device="cuda")
    buf.copy_(before)
    ctx_prep_fold(raw, cos_sin, pos, H, KVH, eps, q_scale, q8, o[1], o[2], torch.tensor([0, C], dtype=torch.int32,
                  device="cuda"), args[2], args[3], args[7], args[8], bmm1, bmm2, cuq, cukv, float(args[32]),
                  int(args[17]))
    torch.cuda.synchronize()
    assert torch.equal(buf.view(torch.uint8), ref_pool.view(torch.uint8))
    assert torch.equal(q8.view(torch.uint8).flatten(), ref[0])
    assert torch.equal(bmm1.view(torch.int32), ref[1].view(torch.int32))
    assert torch.equal(bmm2.view(torch.int32), ref[2].view(torch.int32))
    assert torch.equal(cuq, ref[3]) and torch.equal(cukv, ref[4])
    keep[0].shutdown()
