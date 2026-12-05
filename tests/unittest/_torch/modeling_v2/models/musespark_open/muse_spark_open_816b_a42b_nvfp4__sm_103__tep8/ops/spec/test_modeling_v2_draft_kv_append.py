# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for ``draft_kv_append``: one launch against the built-in per-layer flashinfer appends.

The built-in is ``DFlashWorker._store_context_kv_paged`` itself (two ``.contiguous()`` copies and
``flashinfer.page.append_paged_kv_cache`` per layer) on a stub worker; the launch runs through
``draft_kv_append.store_context_kv_paged`` on a copy of the same pool. The whole pool is compared
bit for bit, except destinations several tokens share (columns clamped to a request's last
allocated slot), whose value must be one of those tokens' rows on both sides (the order is
unspecified on both). Pools: one ``[L, pages, 2, H, page, D]`` tensor and per-layer views
interleaved in one allocation (the KV cache manager V2's layout); the token rows a stride-0 view
(one request). Also: the ``CHECK`` read-back finds nothing after the built-in and finds a planted
difference; CUDA-graph replay with new rows; the ``scope`` binding.
"""

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep8.ops.spec import (  # noqa: E501
    draft_kv_append as dka,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

PAGE = 32


def _pool(g, layers, heads, dim, pages, interleaved, dtype):
    if interleaved:
        layer_elems = 2 * heads * PAGE * dim
        base = torch.randn(pages * layers * layer_elems, generator=g, device="cuda").to(dtype)
        views = [
            torch.as_strided(
                base,
                (pages, 2, heads, PAGE, dim),
                (layers * layer_elems, heads * PAGE * dim, PAGE * dim, dim, 1),
                layer * layer_elems,
            )
            for layer in range(layers)
        ]
    else:
        base = torch.randn(layers, pages, 2, heads, PAGE, dim, generator=g, device="cuda").to(dtype)
        views = list(base.unbind(0))
    return base, views


def _rebind(base, views, other):
    return [
        torch.as_strided(other, v.shape, v.stride(), v.storage_offset() - base.storage_offset())
        for v in views
    ]


def _stub(views, table, indptr):
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    w = DFlashWorker.__new__(DFlashWorker)
    torch.nn.Module.__init__(w)
    w._ctx_paged_append = None
    w._ctx_block_tables = table
    w._ctx_block_indptr = indptr
    w._ctx_page_table = None
    w._ctx_page_size = PAGE
    w._ctx_kv_buf = views
    w._ctx_kv_last_page_len = torch.full((table.shape[0],), PAGE, dtype=torch.int32, device="cuda")
    return w


def _case(g, requests, per, ctx, cap_pages, layers, heads, dim, dtype, pages=64, width=8):
    perm = torch.randperm(pages, generator=g, device="cuda")
    table = perm[: (requests + 2) * width].view(requests + 2, width).to(torch.int32).contiguous()
    indptr = torch.arange(0, (requests + 3) * width, width, dtype=torch.int32, device="cuda")
    rows = torch.arange(requests, device="cuda").unsqueeze(1).expand(requests, per).reshape(-1)
    cols = []
    for r in range(requests):
        c = torch.arange(per, device="cuda") + ctx[r]
        cols.append(
            torch.minimum(c, torch.tensor(cap_pages[r] * PAGE - 1, device="cuda")).clamp(min=0)
        )
    cols = torch.cat(cols)
    kv = torch.randn(requests * per, layers, 2, heads, dim, generator=g, device="cuda").to(dtype)
    k = kv[:, :, 0].contiguous()
    v = kv[:, :, 1]
    return table, indptr, rows, cols, k, v


def _destinations(views, table, indptr, rows, cols):
    """``(layer, page, entry)`` of every (token, layer) the appends write."""
    rows_i32, cols_i32 = rows.to(torch.int32).long(), cols.to(torch.int32).long()
    linear = indptr.long()[rows_i32] * PAGE + cols_i32
    flat = table.flatten()
    pages = flat.long()[linear // PAGE]
    return pages.tolist(), (linear % PAGE).tolist()


def _assert_same(base_a, base_b, views_a, views_b, table, indptr, rows, cols, k, v):
    pages, entries = _destinations(views_a, table, indptr, rows, cols)
    groups = {}
    for t, key in enumerate(zip(pages, entries)):
        groups.setdefault(key, []).append(t)
    bits = torch.int16 if base_a.element_size() == 2 else torch.int32
    masked_a, masked_b = base_a.clone(), base_b.clone()
    for (page, entry), tokens in groups.items():
        if len(tokens) == 1:
            continue
        for layer, (va, vb) in enumerate(zip(views_a, views_b)):
            for kv_idx, src in ((0, k), (1, v)):
                got_a = va[page, kv_idx, :, entry, :]
                got_b = vb[page, kv_idx, :, entry, :]
                cands = [src[t, layer] for t in tokens]
                assert any(torch.equal(got_a.view(bits), c.view(bits)) for c in cands)
                assert any(torch.equal(got_b.view(bits), c.view(bits)) for c in cands)
        for vm_a, vm_b in zip(
            _rebind(base_a, views_a, masked_a), _rebind(base_b, views_b, masked_b)
        ):
            vm_a[page, :, :, entry, :] = 0
            vm_b[page, :, :, entry, :] = 0
    assert torch.equal(masked_a.view(bits), masked_b.view(bits))


CASES = (
    # requests, rows per request, context lengths, allocated pages per request
    (2, 8, (70, 3), (3, 2)),
    (1, 8, (0,), (1,)),
    (1, 4, (31,), (2,)),
    (3, 8, (10, 50, 90), (1, 2, 3)),
    (2, 8, (93, 5), (3, 1)),
    (16, 8, tuple(range(0, 160, 10)), (6,) * 16),
    (31, 8, tuple(range(31)), (2,) * 31),
)


@pytest.mark.parametrize("interleaved", [True, False])
@pytest.mark.parametrize("layers, heads, dim", [(5, 2, 128), (5, 8, 128), (3, 4, 64)])
def test_bitwise_the_builtin_appends(monkeypatch, interleaved, layers, heads, dim):
    pytest.importorskip("flashinfer")
    monkeypatch.setattr(dka, "ENABLED", True)
    monkeypatch.setattr(dka, "CHECK", False)
    for n, (requests, per, ctx, cap) in enumerate(CASES):
        g = torch.Generator(device="cuda").manual_seed(n * 7 + layers + heads)
        pages = (requests + 2) * 8 + 16
        base, views = _pool(g, layers, heads, dim, pages, interleaved, torch.bfloat16)
        table, indptr, rows, cols, k, v = _case(
            g, requests, per, ctx, cap, layers, heads, dim, torch.bfloat16, pages=pages
        )
        base_a, base_b = base.clone(), base.clone()
        views_a, views_b = _rebind(base, views, base_a), _rebind(base, views, base_b)
        from tensorrt_llm._torch.speculative.dflash import DFlashWorker

        wa, wb = _stub(views_a, table, indptr), _stub(views_b, table, indptr)
        DFlashWorker._store_context_kv_paged(wa, k, v, rows, cols)
        assert dka.unsupported_reason(k, v, rows, cols, table.flatten(), indptr, views_b) is None
        dka.store_context_kv_paged(wb, k, v, rows, cols)
        torch.cuda.synchronize()
        assert not torch.equal(base_a, base)
        _assert_same(base_a, base_b, views_a, views_b, table, indptr, rows, cols, k, v)
        # The read-back of the check mode finds the built-in's bytes where the launch writes ...
        stats = torch.zeros(2, dtype=torch.int32, device="cuda")
        dka.draft_kv_append(k, v, rows, cols, table.flatten(), indptr, views_a, stats)
        assert int(stats[0]) == 0, (n, stats)
        # ... and a planted difference at the destination of a token no other token shares.
        pages, entries = _destinations(views_a, table, indptr, rows, cols)
        keys = list(zip(pages, entries))
        t = next(i for i, key in enumerate(keys) if keys.count(key) == 1)
        views_a[layers - 1][pages[t], 1, heads - 1, entries[t], dim - 1] += 1
        stats.zero_()
        dka.draft_kv_append(k, v, rows, cols, table.flatten(), indptr, views_a, stats)
        assert int(stats[0]) == 1, (n, stats)


def test_captured_in_a_graph_follows_new_rows(monkeypatch):
    monkeypatch.setattr(dka, "ENABLED", True)
    g = torch.Generator(device="cuda").manual_seed(5)
    layers, heads, dim = 5, 2, 128
    base, views = _pool(g, layers, heads, dim, 128, True, torch.bfloat16)
    table, indptr, rows, cols, k, v = _case(
        g, 2, 8, (40, 7), (3, 1), layers, heads, dim, torch.bfloat16, pages=128
    )
    s_rows, s_cols, s_k = rows.contiguous().clone(), cols.clone(), k.clone()
    s_kv = torch.empty(16, layers, 2, heads, dim, device="cuda", dtype=torch.bfloat16)
    s_v = s_kv[:, :, 1]
    kv_indices = table.flatten()
    dka.draft_kv_append(s_k, s_v, s_rows, s_cols, kv_indices, indptr, views)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dka.draft_kv_append(s_k, s_v, s_rows, s_cols, kv_indices, indptr, views)
    for step in range(4):
        new = _case(
            torch.Generator(device="cuda").manual_seed(50 + step),
            2,
            8,
            (step * 9, 20 + step),
            (3, 2),
            layers,
            heads,
            dim,
            torch.bfloat16,
            pages=128,
        )
        s_rows.copy_(new[2])
        s_cols.copy_(new[3])
        s_k.copy_(new[4])
        s_v.copy_(new[5])
        want = base.clone()
        dka.draft_kv_append.reference(
            s_k, s_v, s_rows, s_cols, kv_indices, indptr, _rebind(base, views, want)
        )
        graph.replay()
        torch.cuda.synchronize()
        _assert_same(
            base, want, views, _rebind(base, views, want), table, indptr, s_rows, s_cols, s_k, s_v
        )


def test_scope_binds_for_its_duration_only():
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    w = DFlashWorker.__new__(DFlashWorker)
    torch.nn.Module.__init__(w)
    assert "_store_context_kv_paged" not in w.__dict__
    with dka.scope(w):
        assert w._store_context_kv_paged.__func__ is dka.store_context_kv_paged
    assert "_store_context_kv_paged" not in w.__dict__
    assert w._store_context_kv_paged.__func__ is DFlashWorker._store_context_kv_paged
