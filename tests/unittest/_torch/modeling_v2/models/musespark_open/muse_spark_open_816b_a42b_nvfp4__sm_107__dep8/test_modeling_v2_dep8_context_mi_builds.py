# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The multi-instance context FMHA's builds ``lean`` and ``spool`` (ctx levers ``mi_fmha_lean`` / ``mi_fmha_spool``):
O bitwise the served build's through the package's launcher (plan, workspace, stream-K pieces, merge) on calls with one
and many requests, partial last pages whose bytes past the last key are E4M3 NaN, a split call and the A+ helper's (16, 2)
heads; the repacked plans of ``mi_repack`` (same units on other CTAs) bitwise the served plans on calls of several requests
and unchanged on one; and the lever names' rules."""

import pytest
import torch

pytest.importorskip("cutlass")

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E402
    ctx_levers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_mi_fmha import (  # noqa: E402
    plan as mi,
)

D, PG = 64, 32
#: (query heads, KV heads, new rows per request, prefix per request)
CALLS = {
    "one_request_prefix": (128, 16, [2048], [30000]),
    "many_requests": (128, 16, [32, 100, 128, 255, 384, 777, 1000], [0, 1, 4095, 4096, 9000, 12345, 20000]),
    "split": (128, 16, [128], [16384 - 128]),
    "helper_share": (16, 2, [4096], [20000]),
    # two requests of planned cost per CTA above plan.REPACK_MIN_IDEAL (mi_repack repacks it)
    "two_requests": (128, 16, [4096, 2048], [40000, 20000]),
}


def _sm103():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


def _call(h, kvh, q_lens, prefixes, seed=7):
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(seed)
    kv_lens = [p + n for p, n in zip(prefixes, q_lens)]
    cu = [0]
    for n in q_lens:
        cu.append(cu[-1] + n)
    q = (torch.randn(cu[-1], h, D, device=dev, generator=gen) * 2.0).to(torch.float8_e4m3fn)
    npages = [-(-kv // PG) for kv in kv_lens]
    tot = sum(npages)
    perm = torch.randperm(2 * tot, generator=torch.Generator().manual_seed(seed)).to(torch.int32)
    pool = torch.randn(2 * tot, kvh, PG, D, device=dev, generator=gen).to(torch.float8_e4m3fn)
    table = torch.zeros(len(q_lens), 2, max(npages), dtype=torch.int32)
    a = 0
    for b, np_ in enumerate(npages):
        table[b, 0, :np_] = perm[a:a + np_]
        table[b, 1, :np_] = perm[tot + a:tot + a + np_]
        tail = kv_lens[b] - (np_ - 1) * PG
        if tail < PG:  # bytes past the request's last key: E4M3 NaN (the kernel zeroes V there and masks K)
            for kind in (0, 1):
                pool.view(torch.uint8)[int(table[b, kind, np_ - 1]), :, tail:, :] = 0x7F
        a += np_
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    plan = mi.plan_context_fmha(q_lens, kv_lens, num_ctas=sms, num_heads=h, num_kv_heads=kvh, device=dev)
    ws = mi.MultiInstanceWorkspace()
    ws.reserve(mi.max_slots(sms), mi.NUM_INST, dev)
    args = (q, pool, table.to(dev).contiguous(), torch.tensor(cu, dtype=torch.int32, device=dev),
            torch.tensor(kv_lens, dtype=torch.int32, device=dev), plan,
            torch.tensor([0.125 * 1.4426950408889634], dtype=torch.float32, device=dev),
            torch.ones(1, dtype=torch.float32, device=dev))
    return args, ws, (cu[-1], h, D)


def _run(build, args, ws, shape):
    out = torch.full(shape, float("nan"), dtype=torch.bfloat16, device="cuda")
    mi.set_kernel(build)
    try:
        mi.paged_context_fmha_multi_instance(*args, out, ws)
    finally:
        mi.set_kernel("served")
    torch.cuda.synchronize()
    return out


def _plan(q_lens, prefixes, repack, device, h=128, kvh=16, sms=148):
    kv_lens = [p + n for p, n in zip(prefixes, q_lens)]
    mi.set_repack(repack)
    try:
        return mi.plan_context_fmha(q_lens, kv_lens, num_ctas=sms, num_heads=h, num_kv_heads=kvh, device=device)
    finally:
        mi.set_repack(0)


def _units(plan):
    return sorted(map(tuple, plan.units[: plan.num_units].tolist()))


@pytest.mark.skipif(not _sm103(), reason="the multi-instance kernel is built for sm103")
@pytest.mark.parametrize("call", [c for c in CALLS if c != "two_requests"])
@pytest.mark.parametrize("build", ["lean", "spool"])
def test_build_bitwise_served(call, build):
    args, ws, shape = _call(*CALLS[call])
    if call == "split":
        assert args[5].num_slots > 0 and args[5].merge_meta is not None
    ref = _run("served", args, ws, shape)
    assert bool(torch.isfinite(ref).all())
    out = _run(build, args, ws, shape)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


def test_set_kernel_names():
    assert mi.kernel_name() == "served"
    with pytest.raises(ValueError):
        mi.set_kernel("fast")
    assert set(ctx_levers.MI_BUILDS.values()) <= set(mi.KERNELS)
    assert set(ctx_levers.MI_BUILDS) <= set(ctx_levers.LEVERS)


@pytest.mark.parametrize("named, match", [("mi_fmha_lean", "need context_mi_fmha"),
                                          ("context_mi_fmha,mi_fmha_lean,mi_fmha_spool", "at most one")])
def test_build_lever_rules(named, match):
    with pytest.raises(ValueError, match=match):
        ctx_levers.construct_ctx_levers(object(), object(), object(), {ctx_levers.ENV: named})


@pytest.mark.parametrize("q_lens, prefixes", [([8192], [100000]), ([128], [16384 - 128]), ([33], [0]),
                                              ([33, 100, 777], [1, 4095, 12345])])
def test_repack_keeps_a_single_request_or_small_plan(q_lens, prefixes):
    a = _plan(q_lens, prefixes, 0, torch.device("cpu"))
    b = _plan(q_lens, prefixes, 2, torch.device("cpu"))
    assert torch.equal(a.units, b.units) and torch.equal(a.cta_off, b.cta_off)


@pytest.mark.parametrize("q_lens, prefixes", [([4096, 4096, 2048], [50000, 150000, 0]), ([8192, 1536], [300000, 8000]),
                                              ([2048] * 4, [100000, 30000, 0, 60000])])
def test_repack_moves_units_only(q_lens, prefixes):
    a = _plan(q_lens, prefixes, 0, torch.device("cpu"))
    b = _plan(q_lens, prefixes, 2, torch.device("cpu"))
    assert a.ideal >= mi.REPACK_MIN_IDEAL and not torch.equal(a.units, b.units)
    assert _units(a) == _units(b)
    assert a.makespan == b.makespan and a.ideal == b.ideal and a.num_slots == b.num_slots
    assert (a.merge_meta is None) == (b.merge_meta is None)
    if a.merge_meta is not None:
        assert torch.equal(a.merge_meta, b.merge_meta) and torch.equal(a.merge_slots, b.merge_slots)


@pytest.mark.skipif(not _sm103(), reason="the multi-instance kernel is built for sm103")
@pytest.mark.parametrize("call", ["two_requests", "many_requests"])
@pytest.mark.parametrize("build", ["served", "spool"])
def test_repack_bitwise_served(call, build):
    h, kvh, q_lens, prefixes = CALLS[call]
    args, ws, shape = _call(h, kvh, q_lens, prefixes)
    ref = _run(build, args, ws, shape)
    mi.set_repack(2)
    try:
        args2, _, _ = _call(h, kvh, q_lens, prefixes)
    finally:
        mi.set_repack(0)
    assert _units(args2[5]) == _units(args[5]) and args2[5].makespan == args[5].makespan
    if call == "two_requests":   # the repack ran: the same units in another order
        assert args[5].ideal >= mi.REPACK_MIN_IDEAL and not torch.equal(args2[5].units, args[5].units)
    out = _run(build, args2, ws, shape)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


def test_repack_lever_rule():
    with pytest.raises(ValueError, match="needs context_mi_fmha"):
        ctx_levers.construct_ctx_levers(object(), object(), object(), {ctx_levers.ENV: "mi_repack"})
    assert "mi_repack" in ctx_levers.LEVERS and mi.repack_min_requests() == 0

