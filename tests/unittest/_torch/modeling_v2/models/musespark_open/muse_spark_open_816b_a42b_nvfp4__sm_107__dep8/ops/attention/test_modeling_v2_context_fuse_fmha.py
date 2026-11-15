# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry context_fuse_fmha (the owned FUSE kernel, both MMA K builds).

Every cell of ``ContextFuseFmha.CELLS`` -- chunks of 1 to 8,192 new tokens on prefixes of 0 to
139,008 cached ones, one to five requests, a mixed batch, at MMA K 64 and 32 -- runs the op on a
paged FP8 pool in the KV cache manager V2's layout (K half page ``2 j``, V half page ``2 j + 1``)
with unit-variance cache values and queries folded as the fast path folds them, ``e4m3(Q * c)``
for BF16 queries of RMS 2 per element and ``c = log2 e / 8``, and gates it against the entry's
``reference`` (a base-2 softmax over the same e4m3 values, true fp32 products, rounded once):
relative L2 at most 4 % over the call and 6 % for any request -- the bands the context route's
generation-kernel entry is held to on the same data distribution (that kernel measured 1.82 %).

The band cannot see a mask off by a few keys on a long prefix, so the mask is gated exactly:

* causal: replacing the last key and value of every request changes no output bit of any row but
  each request's last (and changes the last);
* stale page tails: large finite bytes (e4m3 448) and NaN bytes in the unused slots of each
  request's last K and V page change no output bit (the kernel zeroes the V rows past the KV length
  in shared memory before the MMA reads them and masks the K rows like any key past a row's limit).

Also: repeated calls are bitwise equal; a CUDA-graph replay of the call is bitwise the eager call;
every row of the call is written and no other; the two MMA K builds agree to well under the kernel's
own error (not bitwise: another accumulation grouping); the unit table covers every (request, KV
head, 32-token block) once in the kernel's order; and the guard refuses what the launch would answer
wrongly.
"""

from __future__ import annotations

import importlib
import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention import (  # noqa: E501
    context_fuse_fmha as module,
)

op = module.context_fuse_fmha
library = importlib.import_module(module.__name__.rsplit(".", 1)[0] + "._fuse_fmha.library")

__extra_import_path__ = ["../../../../..", "."]
from _decode_cases import FP8, HEAD_DIM, HEADS, PAGE, pool, rel_l2  # noqa: E402
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "context_fuse_fmha requires a CUDA device"

LOG2E = 1.4426950408889634
SCALE = HEAD_DIM**-0.5
C = SCALE * LOG2E
_STEPS: dict = {}


def parse(case: str):
    """``RxN@P`` or ``N1:P1+N2:P2+...`` -> (new tokens, prefixes) per request."""
    if "@" in case:
        rn, prefix = case.split("@")
        reqs, new = (int(x) for x in rn.split("x"))
        return [new] * reqs, [int(prefix)] * reqs
    pairs = [tuple(int(x) for x in t.split(":")) for t in case.split("+")]
    return [n for n, _ in pairs], [p for _, p in pairs]


def fold(q_bf16: torch.Tensor) -> torch.Tensor:
    """The fast path's fold on the host: f32 product, saturate, round to e4m3."""
    return (q_bf16.float() * torch.tensor(C, dtype=torch.float32)).clamp(-448, 448).to(FP8)


def step(case: str, seed: int):
    """``(args dict without out / mma_k, news, lengths)`` of one call."""
    if case not in _STEPS:
        _STEPS.clear()  # one pool at a time: the largest is 1.44 GB
        news, prefixes = parse(case)
        lengths = [n + p for n, p in zip(news, prefixes)]
        halves, block_tables, _ = pool(len(news), lengths, seed)
        tokens = sum(news)
        g = torch.Generator(device="cuda").manual_seed(seed + 1)
        q = fold((torch.randn(tokens, HEADS, HEAD_DIM, device="cuda", generator=g) * 2.0).to(torch.bfloat16))
        reqs, units = module.tables(news, lengths)
        args = dict(
            q=q.contiguous(),
            kv_pool=halves,
            block_tables=block_tables,
            reqs=reqs.cuda(),
            units=units.cuda(),
            bmm1=torch.tensor([SCALE / C, 1.0], dtype=torch.float32, device="cuda"),
            bmm2=torch.ones(1, dtype=torch.float32, device="cuda"),
        )
        _STEPS[case] = (args, news, lengths)
    return _STEPS[case]


def built_here(mma_k: int) -> None:
    """Skip an item whose MMA K this GPU has no build of (sm_103a builds K = 32 only; its refusal of K = 64 is
    ``test_an_mma_k_not_built_here_is_refused``)."""
    if mma_k not in library.mma_ks_here():
        pytest.skip(f"no MMA K {mma_k} build on sm_{''.join(map(str, torch.cuda.get_device_capability()))}")


def run(args, mma_k: int, rows_extra: int = 0) -> torch.Tensor:
    built_here(mma_k)
    out = torch.full(
        (args["q"].shape[0] + rows_extra, HEADS * HEAD_DIM), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    return op(**args, out=out, mma_k=mma_k)


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell(cell, certifying):
    case, mma_k = cell.spec["case"], cell.spec["mma_k"]
    built_here(mma_k)
    certifying(op)
    args, news, _ = step(case, zlib.crc32(case.encode()))
    out = run(args, mma_k, rows_extra=3)
    tokens = sum(news)
    assert not torch.isnan(out[:tokens]).any(), "a row of the call was not written"
    assert torch.isnan(out[tokens:]).all(), "a row past the call was written"
    ref = op.reference(**args, out=out, mma_k=mma_k).reshape(-1, HEADS * HEAD_DIM)
    total = rel_l2(out[:tokens], ref)
    offsets = [0]
    for n in news:
        offsets.append(offsets[-1] + n)
    worst = max(rel_l2(out[a:b], ref[a:b]) for a, b in zip(offsets, offsets[1:]) if b > a)
    print(f"{case} K{mma_k}: rel-L2 vs the reference {total:.4%} (worst request {worst:.4%})")
    assert total <= 0.04 and worst <= 0.06, (total, worst)


def _poke(args, lengths, which: str, value: int):
    """Write ``value`` bytes into each request's last key/value slot (``"last"``) or into the unused
    slots past its KV length in its last page (``"tail"``); returns the undo."""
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


@pytest.mark.parametrize("mma_k", [64, 32])
@pytest.mark.parametrize("case", ["3x1001@4097", "2x64@139008", "1x8192@0", "2x40@64"])
def test_no_row_sees_a_later_key(case, mma_k):
    """Bottom-right causal: only each request's last row attends its last key."""
    args, news, lengths = step(case, zlib.crc32(case.encode()))
    before = run(args, mma_k)
    saved = _poke(args, lengths, "last", 0x7E)  # e4m3 448
    try:
        after = run(args, mma_k)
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


@pytest.mark.parametrize("mma_k", [64, 32])
@pytest.mark.parametrize("value", [0x7E, 0x7F], ids=["e4m3_448", "nan"])
@pytest.mark.parametrize("case", ["3x1001@4097", "5x16@139008", "2x40@64"])
def test_stale_page_tails_are_never_read(case, value, mma_k):
    args, _, lengths = step(case, zlib.crc32(case.encode()))
    assert any(length % PAGE for length in lengths)
    clean = run(args, mma_k)
    saved = _poke(args, lengths, "tail", value)
    try:
        dirty = run(args, mma_k)
    finally:
        _undo(saved)
    assert not torch.isnan(dirty).any()
    assert torch.equal(bits(clean), bits(dirty))


@pytest.mark.parametrize("mma_k", [64, 32])
@pytest.mark.parametrize("case", ["5x1600@139008", "5x16@139008", "1600:139008+700:2000+1:500+333:64+1024:0"])
def test_repeated_calls_are_bitwise_equal(case, mma_k):
    args, _, _ = step(case, zlib.crc32(case.encode()))
    first = run(args, mma_k)
    for _ in range(3):
        assert torch.equal(bits(run(args, mma_k)), bits(first))


@pytest.mark.parametrize("mma_k", [64, 32])
@pytest.mark.parametrize("case", ["3x1001@4097", "1600:139008+700:2000+1:500+333:64+1024:0"])
def test_a_graph_replay_is_the_eager_call(case, mma_k):
    """The launch is capturable (no host sync, tensor maps by value): a replay with the same operands,
    and one after the operands' values changed in place, equal eager calls on them bitwise."""
    args, _, _ = step(case, zlib.crc32(case.encode()))
    out = torch.full((args["q"].shape[0], HEADS * HEAD_DIM), float("nan"), dtype=torch.bfloat16, device="cuda")
    eager = run(args, mma_k)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        op(**args, out=out, mma_k=mma_k)  # warm on the capture stream
        with torch.cuda.graph(graph, stream=stream):
            op(**args, out=out, mma_k=mma_k)
    torch.cuda.current_stream().wait_stream(stream)
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(bits(out), bits(eager))
    saved = args["q"].clone()
    try:
        g = torch.Generator(device="cuda").manual_seed(77)
        args["q"].copy_(fold((torch.randn(saved.shape, device="cuda", generator=g) * 2.0).to(torch.bfloat16)))
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(bits(out), bits(run(args, mma_k)))
    finally:
        args["q"].copy_(saved)


@pytest.mark.parametrize("case", ["5x1600@139008", "3x1001@4097", "1x8192@0"])
def test_the_two_mma_k_builds_agree_to_well_under_the_error(case):
    built_here(64)
    args, _, _ = step(case, zlib.crc32(case.encode()))
    k64, k32 = run(args, 64), run(args, 32)
    ref = op.reference(**args, out=k64, mma_k=64).reshape(-1, HEADS * HEAD_DIM)
    e64, e32, between = rel_l2(k64, ref), rel_l2(k32, ref), rel_l2(k64, k32)
    print(f"{case}: K64 {e64:.5%} K32 {e32:.5%} vs the reference; K64 vs K32 {between:.5%}")
    assert between <= 1e-3
    assert abs(e64 - e32) <= 0.02 * e32


def test_an_mma_k_not_built_here_is_refused():
    """A device builds only its ``library.ARCH_BUILDS`` MMA K (sm_103a: K = 32; sm_107a: 32 and 64); asking for another
    raises before any compile."""
    missing = [k for k in library.MMA_KS if k not in library.mma_ks_here()]
    if not missing:
        pytest.skip("every MMA K is built on this GPU")
    for k in missing:
        with pytest.raises(RuntimeError, match=f"no MMA K {k} build"):
            library.arch_target(k)


def test_the_unit_table_is_the_kernels_order():
    reqs, units = module.tables([40, 1, 0, 65], [104, 501, 7, 65])
    assert reqs.tolist() == [[0, 40, 104, 0], [40, 1, 501, 0], [41, 0, 7, 0], [41, 65, 65, 0]]
    expect = [[0, h, t, 0] for h in range(16) for t in (0, 32)]
    expect += [[1, h, 0, 0] for h in range(16)]
    expect += [[3, h, t, 0] for h in range(16) for t in (0, 32, 64)]
    assert units.tolist() == expect
    assert units.dtype == reqs.dtype == torch.int32


def test_guard():
    args, _, _ = step("2x40@64", 5)
    out = torch.empty(args["q"].shape[0], HEADS * HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    good = dict(args, out=out, mma_k=64)
    op.is_valid(**good)
    # unfolded queries: scale words {s, c} with c != 1 are the served contract (the SM32 kernel scales the scores by c)
    op.is_valid(**dict(good, bmm1=torch.tensor([SCALE, C], dtype=torch.float32, device="cuda")))
    with pytest.raises(ValueError, match="MMA K"):
        op.is_valid(**dict(good, mma_k=16))
    with pytest.raises(ValueError, match="units"):
        op.is_valid(**dict(good, units=args["units"][1:].contiguous()))
    short = args["reqs"].clone()
    short[0, 2] = 10
    with pytest.raises(ValueError, match="request 0"):
        op.is_valid(**dict(good, reqs=short))
    with pytest.raises(ValueError, match="out"):
        op.is_valid(**dict(good, out=out[:, : HEADS * HEAD_DIM // 2]))
    table = args["block_tables"].clone()
    table[0, 1, 0] = args["kv_pool"].shape[0]
    with pytest.raises(ValueError, match="outside the pool"):
        op.is_valid(**dict(good, block_tables=table))
    with pytest.raises(ValueError, match="q must be"):
        op.is_valid(**dict(good, q=args["q"].view(torch.uint8)))


# ----------------------------------------------------------------------------------------------- head split (A')

def _split_units(units: torch.Tensor, first: int, count: int, rebase: bool) -> torch.Tensor:
    """The units of KV heads ``first .. first + count - 1`` in the kernel's order; ``rebase``: KV head - ``first``."""
    keep = (units[:, 1] >= first) & (units[:, 1] < first + count)
    sel = units[keep].clone()
    if rebase:
        sel[:, 1] -= first
    return sel.contiguous()


@pytest.mark.parametrize("mma_k", [64, 32])
@pytest.mark.parametrize("first", [0, 6, 14])
@pytest.mark.parametrize("case", ["2x512@4096", "3x1001@4097", "1x1024@0"])
def test_a_head_split_is_bitwise_the_full_call(case, first, mma_k):
    """Head split (HEAD_OFFLOAD.md section 7): a helper runs 2 KV heads of a chunk from a COMPACT pool [sub-pages, 2, 32, 64]
    and compact queries [tokens, 16, 64] (the receive buffers), units rebased to KV heads 0 / 1, into a compact output
    [tokens, 16 x 64]; the owner runs its kept heads from the served pool with the units filtered. Both are bitwise the
    full call's columns of those heads (the kernel addresses heads only through its two tensor maps and the O column), and
    the owner's filtered launch writes no other column."""
    args, _, _ = step(case, zlib.crc32(case.encode()))
    full = run(args, mma_k)
    q3 = args["q"].view(args["q"].shape[0], HEADS, HEAD_DIM)
    cols = slice(8 * first * HEAD_DIM, 8 * (first + 2) * HEAD_DIM)
    # helper: compact receive buffers
    helper = dict(args, q=q3[:, 8 * first:8 * (first + 2)].contiguous(),
                  kv_pool=args["kv_pool"][:, first:first + 2].contiguous(),
                  units=_split_units(args["units"], first, 2, rebase=True))
    out = torch.full((q3.shape[0], 16 * HEAD_DIM), float("nan"), dtype=torch.bfloat16, device="cuda")
    op(**helper, out=out, mma_k=mma_k)
    assert torch.equal(bits(out), bits(full[:, cols]))
    # owner: the served buffers, its kept heads only
    owner = dict(args, units=_split_units(args["units"], first, 2, rebase=False))
    out = torch.full_like(full, float("nan"))
    op(**owner, out=out, mma_k=mma_k)
    assert torch.equal(bits(out[:, cols]), bits(full[:, cols]))
    rest = torch.ones(out.shape[1], dtype=torch.bool, device="cuda")
    rest[cols] = False
    assert bool(torch.isnan(out[:, rest]).all())


def test_the_head_split_entry_refuses_a_query_head_count_off_the_groups():
    built_here(32)
    args, _, _ = step("1x1024@0", 7)
    q3 = args["q"].view(args["q"].shape[0], HEADS, HEAD_DIM)
    bad = dict(args, q=q3[:, :24].contiguous(), kv_pool=args["kv_pool"][:, :2].contiguous(),
               units=_split_units(args["units"], 0, 2, rebase=True))
    out = torch.empty((q3.shape[0], 24 * HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="qheads == 8 x kvheads"):
        op(**bad, out=out, mma_k=32)
