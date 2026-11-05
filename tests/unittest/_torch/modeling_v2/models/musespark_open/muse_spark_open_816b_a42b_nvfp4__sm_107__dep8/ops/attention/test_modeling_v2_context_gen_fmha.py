# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry context_gen_fmha.

Every cell of ``ContextGenFmha.CELLS`` -- chunks of 1 to 8,192 new tokens on prefixes of 0
to 139,008 cached ones, one to five requests, a mixed batch -- runs the op on a paged FP8
pool in the KV cache manager V2's layout (the page table the context preprocess builds:
K half page ``2 j``, V half page ``2 j + 1``) with e4m3 queries of RMS 2 per element and
unit-variance cache values, and gates it against the entry's ``reference`` (softmax
attention over the same e4m3 values, true fp32 products, rounded once): relative L2 at most
4 % over the call and 6 % for any request. The kernel's error on this data distribution was
measured at 1.82 % (5 x 1,600 on 139,008, 32 rows per request, an fp64 reference; the same
generation cubin through the same flashinfer entry, job 954482, where the context kernel
measured 1.93 %); 4 % is about twice that.

The band cannot see a mask that is off by a few keys on a long prefix, so the mask is gated
exactly:

* causal: replacing the last key and value of every request changes no output bit of any
  row but each request's last (and changes the last);
* stale page tails: large finite bytes (e4m3 448) in the unused slots of each request's last
  K and V page change no output bit.

Also: repeated calls are bitwise equal; every output row is written; and the guard refuses a
workspace smaller than the multi-CTA-KV scratch bound, scale words that disagree, and a request
with more new tokens than KV length.
"""

from __future__ import annotations

import math
import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention import (  # noqa: E501
    context_gen_fmha as module,
)

op = module.context_gen_fmha

__extra_import_path__ = ["../../../../..", "."]
from _decode_cases import FP8, HEAD_DIM, HEADS, PAGE, pool, rel_l2  # noqa: E402
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "context_gen_fmha requires a CUDA device"

SCALE = HEAD_DIM**-0.5
_STEPS: dict = {}


def parse(case: str):
    """``RxN@P`` or ``N1:P1+N2:P2+...`` -> (new tokens, prefixes) per request."""
    if "@" in case:
        rn, prefix = case.split("@")
        reqs, new = (int(x) for x in rn.split("x"))
        return [new] * reqs, [int(prefix)] * reqs
    pairs = [tuple(int(x) for x in t.split(":")) for t in case.split("+")]
    return [n for n, _ in pairs], [p for _, p in pairs]


def sm_count() -> int:
    return torch.cuda.get_device_properties(0).multi_processor_count


def step(case: str, seed: int):
    """``(args dict, news, lengths)`` of one call: pool, page table, lengths, queries, words."""
    if case not in _STEPS:
        _STEPS.clear()  # one pool at a time: the largest is 1.44 GB
        news, prefixes = parse(case)
        lengths = [n + p for n, p in zip(news, prefixes)]
        halves, block_tables, kv_lens = pool(len(news), lengths, seed)
        tokens = sum(news)
        g = torch.Generator(device="cuda").manual_seed(seed + 1)
        q = (torch.randn(tokens, HEADS, HEAD_DIM, device="cuda", generator=g) * 2.0).clamp(-448, 448).to(FP8)
        cu = torch.zeros(len(news) + 1, dtype=torch.int32, device="cuda")
        cu[1:] = torch.cumsum(torch.tensor(news, dtype=torch.int32, device="cuda"), 0)
        bmm1 = torch.tensor([SCALE, SCALE * module.LOG2E], dtype=torch.float32, device="cuda")
        bmm2 = torch.ones(1, dtype=torch.float32, device="cuda")
        from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

        counter = torch.zeros(
            get_trtllm_gen_multi_ctas_kv_counter_bytes(len(news), HEADS, sm_count()),
            dtype=torch.uint8,
            device="cuda",
        )
        args = dict(
            q=q,
            kv_pool=halves,
            block_tables=block_tables,
            seq_lens_kv=kv_lens,
            cu_q_seqlens=cu,
            max_q_len=max(news),
            max_kv_len=max(lengths),
            bmm1_scale=bmm1,
            bmm2_scale=bmm2,
            workspace=torch.empty(module.scratch_bytes(sm_count()), dtype=torch.uint8, device="cuda"),
            counter=counter,
            out=None,
            enable_pdl=True,
        )
        _STEPS[case] = (args, news, lengths)
    return _STEPS[case]


def run(args) -> torch.Tensor:
    call = dict(args)
    call["out"] = torch.full(
        (args["q"].shape[0], HEADS, HEAD_DIM), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    return op(**call)


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell(cell, certifying):
    certifying(op)
    case = cell.spec["case"]
    args, news, _ = step(case, zlib.crc32(case.encode()))
    out = run(args)
    assert not torch.isnan(out).any(), "an output row was not written"
    ref = op.reference(**dict(args, out=out))
    total = rel_l2(out, ref)
    offsets = [0]
    for n in news:
        offsets.append(offsets[-1] + n)
    worst = max(rel_l2(out[a:b], ref[a:b]) for a, b in zip(offsets, offsets[1:]) if b > a)
    print(f"{case}: rel-L2 vs the reference {total:.4%} (worst request {worst:.4%})")
    assert total <= 0.04 and worst <= 0.06, (total, worst)


def _poke(args, lengths, which: str, value: int):
    """Write ``value`` bytes into each request's last key/value slot (``which = "last"``) or into
    the unused slots past its KV length in its last page (``"tail"``); returns the undo."""
    halves = args["kv_pool"].view(torch.uint8)
    tables = args["block_tables"]
    saved = []
    for r, length in enumerate(lengths):
        page = (length - 1) // PAGE
        slot = (length - 1) % PAGE
        for kv in (0, 1):
            entry = int(tables[r, kv, page])
            region = halves[entry, :, slot : slot + 1] if which == "last" else halves[entry, :, slot + 1 :]
            saved.append((region, region.clone()))
            region.fill_(value)
    return saved


def _undo(saved):
    for region, old in saved:
        region.copy_(old)


@pytest.mark.parametrize("case", ["3x1001@4097", "2x64@139008", "1x8192@0"])
def test_no_row_sees_a_later_key(case):
    """Bottom-right causal: only each request's last row attends its last key."""
    args, news, lengths = step(case, zlib.crc32(case.encode()))
    before = run(args)
    saved = _poke(args, lengths, "last", 0x7E)  # e4m3 448
    try:
        after = run(args)
    finally:
        _undo(saved)
    last_rows = set()
    offset = 0
    for n in news:
        offset += n
        last_rows.add(offset - 1)
    keep = torch.tensor([t not in last_rows for t in range(before.shape[0])], device="cuda")
    assert torch.equal(bits(before)[keep], bits(after)[keep])
    assert not torch.equal(bits(before)[~keep], bits(after)[~keep])


@pytest.mark.parametrize("case", ["3x1001@4097", "5x16@139008"])
def test_stale_page_tails_are_never_read(case):
    args, _, lengths = step(case, zlib.crc32(case.encode()))
    assert any(length % PAGE for length in lengths)
    clean = run(args)
    saved = _poke(args, lengths, "tail", 0x7E)  # e4m3 448 (served page tails hold stale finite values)
    try:
        dirty = run(args)
    finally:
        _undo(saved)
    assert torch.equal(bits(clean), bits(dirty))


@pytest.mark.parametrize("case", ["5x1600@139008", "5x16@139008", "1600:139008+700:2000+1:500+333:64+1024:0"])
def test_repeated_calls_are_bitwise_equal(case):
    args, _, _ = step(case, zlib.crc32(case.encode()))
    first = run(args)
    for _ in range(3):
        assert torch.equal(bits(run(args)), bits(first))


def test_guard():
    args, _, _ = step("2x64@139008", 5)
    small = dict(args, workspace=args["workspace"][: module.scratch_bytes(sm_count()) // 4], out=None)
    with pytest.raises(ValueError, match="workspace"):
        op.is_valid(**small)
    words = torch.tensor([SCALE, SCALE], dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match="log2 e"):
        op.is_valid(**dict(args, bmm1_scale=words))
    short = args["seq_lens_kv"].clone()
    short[0] = 10
    with pytest.raises(ValueError, match="new tokens"):
        op.is_valid(**dict(args, seq_lens_kv=short))
    with pytest.raises(ValueError, match="max_q_len"):
        op.is_valid(**dict(args, max_q_len=8))
    op.is_valid(**args)


def test_scratch_bound_is_the_engine_rule_with_margin():
    """256 rows per CTA at one CTA per SM, two fp32 statistics and a 16-bit partial row each
    (``AttentionOp::getFmhaMultiCtasKvScratchSize``), doubled."""
    rows = 256 * 212
    assert module.scratch_bytes(212, 64) == 2 * (rows * 8 + rows * 128) + 4096
    assert math.isclose(module.LOG2E, 1.0 / math.log(2.0), rel_tol=1e-15)
