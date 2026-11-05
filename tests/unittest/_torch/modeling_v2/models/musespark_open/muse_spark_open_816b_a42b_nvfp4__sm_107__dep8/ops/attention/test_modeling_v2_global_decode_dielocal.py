# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry global_decode_dielocal (and its die tables).

The pool is a flat 2 MiB aligned allocation in the co-located slot geometry: 1 MiB slots, a layer's
K page at ``k_page * 32 KiB`` of the slot and its V page 128 KiB later; block entries are 32 KiB page
indices (``slot * 32``), as the KV cache manager V2's block-offset K entries. Values are N(0, 1) cast
to e4m3; queries are BF16 of RMS 5.47 per head (the attention study's).

* Every cell of ``GlobalDecodeDielocal.CELLS`` (seven shapes, each with the L2 prefetch off and two
  blocks ahead) against ``reference`` (fp64 attention with the exact BF16 queries): relative L2 at most
  0.3 % over the batch and 0.5 % for any (request, KV head). The kernel family's error at the served
  shape was measured at 0.1766 % pooled / 0.2307 % worst pair (0.1774 / 0.2203 % on served tables);
  the bands are about 1.7 x / 2.2 x that. A wrong page, a wrong head or a lost block lands far outside
  (one 32-token block of 4,426 alone moves a row by more).
* S7b's kernel (one ``k2::k_attnK`` node, the merge in its epilogue) is bitwise S6a's two-kernel form
  (``k_attnD`` + the PDL merge ``k_merge11<5>``, the test build's ``dep8_dielocal_attn_s6a``) with
  either prefetch distance, outputs and partials, on the served shape, served-like and edge lengths,
  an odd batch and a 2-chunk table; and its counters (tickets, arrival counters, merge counters) are
  zero after every launch, whatever the batch, capacity or mode (the next launch needs no reset).
* Determinism (per allocation: one pool, its tables and the blocks' placement) and the die tables' role:
  repeated calls, the die-agnostic mode and an inverted SM table are bitwise the die-local call (the SM
  table changes the speed only); an inverted page-parity table regroups the two roles' partial sums
  (every block still once): within 1e-3 relative L2 of it. Another allocation of the same content
  learns other page parities and so differs in bits too (review R7 h); no test here compares across
  allocations.
* NaN-safe tails: e4m3 NaN bytes planted in the unwritten tail of every partial last page (V and K)
  change no output bit.
* A CUDA graph of the launch, replayed with two alternating (queries, lengths) sets at the captured
  addresses, is bitwise the eager calls.
* The merge epilogue under a delayed producer, eagerly and inside a CUDA graph (test build: request 0's
  partials stored about 20 / 100 us late, every partial poisoned with NaN before): the served wait is
  bitwise the undelayed call at both delays with either prefetch distance; the no-wait epilogue
  (negative control) is not, at one of them at least; the counters are zero afterwards.
* Both loaded kernels are the measured builds (96 registers, no local memory); the guard refuses what
  the kernel would answer wrongly.
* A pool of an odd number of 1 MiB slots: blocks in its last slot (a half 2 MiB page) read the
  page-parity table's spare entry, never the bytes after the table (S6a review finding 2).
* Die tables: learned on the test pool with every SM labelled and each die >= 100 SMs; on a >= 16 GiB
  pool the whole boot check passes, and fails for an inverted page-parity table and for a swapped SM
  table (the wrong-die-table negative controls: the fallback fires instead of a silent slowdown).
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.global_decode_dielocal import (  # noqa: E501
    die_tables,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention import (  # noqa: E501
    global_decode_dielocal as module,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention._dielocal import (  # noqa: E501
    library as libmod,
)

op = module.global_decode_dielocal

__extra_import_path__ = ["../../../../..", "."]
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "global_decode_dielocal requires a CUDA device"

POOL_BYTES = 6 << 30
SLOT = 1 << 20
ENTRIES_PER_SLOT = SLOT // module.PAGE_BYTES
#: Slots reserved for the requests' last blocks (one each, never shared), so a planted tail is no other block.
TAIL_SLOTS = 64
LAYER_K_PAGE = 9  # local layer 5 in the co-located order K(4a..4a+3) V(4a..4a+3)
SM_SCALE = module.HEAD_DIM**-0.5
FP8 = torch.float8_e4m3fn
_STATE: dict = {}


def _aligned(nbytes: int) -> torch.Tensor:
    raw = torch.empty(nbytes + (2 << 20), dtype=torch.uint8, device="cuda")
    shift = (-raw.data_ptr()) % (2 << 20)
    return raw[shift: shift + nbytes]


def _fill(flat: torch.Tensor, seed: int) -> None:
    g = torch.Generator(device="cuda").manual_seed(seed)
    step = 1 << 28
    for start in range(0, flat.numel(), step):
        end = min(start + step, flat.numel())
        flat[start:end] = torch.randn(end - start, generator=g, device="cuda", dtype=torch.bfloat16).to(FP8).view(torch.uint8)


def state():
    """The test pool, its learned die tables and a workspace (built once)."""
    if not _STATE:
        lib = libmod.library()
        pool = _aligned(POOL_BYTES)
        _fill(pool, 7)
        learned = die_tables.learn(lib, pool)
        _STATE.update(lib=lib, pool=pool, learned=learned, ws=module.make_workspace("cuda"))
    return _STATE


def lengths_of(batch: int, kind: str, kv: int):
    g = torch.Generator().manual_seed(batch * 1000 + kv)
    if kind == "uniform":
        return [kv] * batch
    if kind == "served":
        return [137500 + int(x) for x in torch.randint(0, kv - 137500 + 1, (batch - 1,), generator=g)] + [kv]
    if kind == "edges":
        edges = [1, 31, 32, 33, 4095, 4096, 4097, 141632, 142076, kv - 33, kv - 31, kv - 1, kv]
        rest = [int(x) for x in torch.randint(1, kv + 1, (batch - len(edges),), generator=g)]
        return (edges + rest)[:batch]
    return [int(x) for x in torch.randint(1, kv + 1, (batch,), generator=g)]


def case(batch: int, lengths, seed: int, nbcap: int = module.MAX_BLOCKS):
    """``(table [batch, nbcap] int32, kv_lens, q)``: blocks on random slots, each last block on its own slot."""
    nslots = POOL_BYTES // SLOT
    g = torch.Generator(device="cuda").manual_seed(seed)
    slots = torch.randint(0, nslots - TAIL_SLOTS, (batch, nbcap), generator=g, device="cuda")
    for r, n in enumerate(lengths):
        slots[r, (n - 1) // module.PAGE] = nslots - TAIL_SLOTS + r
    table = (slots * ENTRIES_PER_SLOT).to(torch.int32)
    kv_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    q = torch.randn(batch, module.HEADS, module.HEAD_DIM, generator=g, device="cuda")
    q = (q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True)) * 5.4735).to(torch.bfloat16).contiguous()
    return table, kv_lens, q


def run(table, kv_lens, q, tables=None, mode=0, out=None, prefetch=0):
    st = state()
    out = out if out is not None else torch.empty(q.shape[0], module.HEADS * module.HEAD_DIM, dtype=torch.bfloat16,
                                                  device="cuda")
    op(st["pool"], table, kv_lens, q, out, tables or st["learned"].tables, st["ws"], LAYER_K_PAGE * module.PAGE_BYTES,
       module.COLOCATED_VOFF, module.PAGE_BYTES, table.shape[1], SM_SCALE, mode, prefetch)
    return out


def args_of(table, kv_lens, q, out, prefetch=0, mode=0, ws=None):
    """The library's argument block of ``run``'s call (for the test build's entries)."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention._dielocal.library import (  # noqa: E501
        DlArgs,
    )

    st = state()
    ws = ws or st["ws"]
    tables = st["learned"].tables
    return DlArgs(
        pool=st["pool"].data_ptr(), table=table.data_ptr(), kv_lens=kv_lens.data_ptr(), q=q.data_ptr(),
        out=out.data_ptr(), par=tables.par.data_ptr(), dtab=tables.dtab.data_ptr(), tickets=ws.tickets.data_ptr(),
        done=ws.done.data_ptr(), err=ws.err.data_ptr(), fm=ws.fm.data_ptr(), part_o=ws.part_o.data_ptr(),
        part_ml=ws.part_ml.data_ptr(), entry_bytes=module.PAGE_BYTES, koff=LAYER_K_PAGE * module.PAGE_BYTES,
        voff=module.COLOCATED_VOFF, part_o_numel=ws.part_o.numel(), part_ml_numel=ws.part_ml.numel(),
        done_numel=ws.done.numel(), tickets_numel=ws.tickets.numel(), fm_numel=ws.fm.numel(),
        gmask_bits=module.GMASK_BITS, sm_scale=SM_SCALE, B=q.shape[0], row_stride=table.stride(0),
        nbcap=table.shape[1], chunk=module.CHUNK, mode=mode, steal=1, hint=1, pf=prefetch,
    )


def counters_zero(ws=None) -> bool:
    ws = ws or state()["ws"]
    torch.cuda.synchronize()
    return not (bool(ws.tickets.any()) or bool(ws.done.any()) or bool(ws.fm.any()))


def rel_l2(out, ref):
    o = out.double().view(-1, module.KV_HEADS, 8 * module.HEAD_DIM)
    r = ref.view(-1, module.KV_HEADS, 8 * module.HEAD_DIM)
    per = ((o - r).norm(dim=-1) / r.norm(dim=-1).clamp_min(1e-30)).max().item()
    return float((o - r).norm() / r.norm()), per


def bits(t):
    return t.view(torch.int16)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell(cell, certifying):
    certifying(op)
    spec = cell.spec
    lengths = lengths_of(spec["batch"], spec["lengths"], spec["kv"])
    table, kv_lens, q = case(spec["batch"], lengths, seed=spec["batch"] + spec["kv"])
    out = run(table, kv_lens, q, prefetch=spec["prefetch"])
    torch.cuda.synchronize()
    st = state()
    ref = op.reference(st["pool"], table, kv_lens, q, out, st["learned"].tables, st["ws"],
                       LAYER_K_PAGE * module.PAGE_BYTES, module.COLOCATED_VOFF, module.PAGE_BYTES, table.shape[1],
                       SM_SCALE, 0, spec["prefetch"])
    assert torch.isfinite(out.float()).all()
    pooled, worst = rel_l2(out, ref)
    print(f"{cell.why}: rel-L2 pooled {pooled:.5%} worst (request, KV head) {worst:.5%}")
    assert pooled <= 3e-3 and worst <= 5e-3, (pooled, worst)
    assert counters_zero(), "a launch left its counters non-zero"


#: (batch, lengths kind, kv, capacity): the bitwise comparison's shapes.
S6A_CASES = {
    "served-32x141632": (32, "uniform", 141632, module.MAX_BLOCKS),
    "served-like-32": (32, "served", 142076, module.MAX_BLOCKS),
    "edges-32-capacity": (32, "edges", 147456, module.MAX_BLOCKS),
    "random-17": (17, "random", 147456, module.MAX_BLOCKS),
    "uniform-16x8192-two-chunks": (16, "uniform", 8192, 256),
    "capacity-4426": (32, "uniform", 141632, 4426),
}


@pytest.mark.parametrize("name", list(S6A_CASES), ids=list(S6A_CASES))
def test_bitwise_s6a_two_kernel_form_with_either_prefetch(name):
    """S7b's one-node kernel against S6a's k_attnD + k_merge11<5> (test build), same pool, tables, workspace layout:
    0 differing output elements and 0 differing partial words, for prefetch 0 and 2; the counters zero after each."""
    test_lib = libmod.test_library()
    batch, kind, kv, cap = S6A_CASES[name]
    table, kv_lens, q = case(batch, lengths_of(batch, kind, kv), seed=41 + batch + kv, nbcap=cap)
    ws = state()["ws"]
    nch = -(-cap // module.CHUNK)
    npo, npm = batch * nch * 2 * 2 * 8 * 512, batch * nch * 2 * 2 * 8 * 16
    ref = torch.empty(batch, module.HEADS * module.HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    ws.part_o.view(torch.int32).fill_(-1)
    ws.part_ml.view(torch.int32).fill_(-1)
    rc = test_lib.lib.dep8_dielocal_attn_s6a(args_of(table, kv_lens, q, ref), torch.cuda.current_stream().cuda_stream)
    assert rc == 0, test_lib.error()
    torch.cuda.synchronize()
    ref_po, ref_pm = ws.part_o[:npo].clone(), ws.part_ml[:npm].clone()
    assert counters_zero(), "the reference entry did not restore the zero counters"
    differing = {}
    for prefetch in module.PREFETCH_DISTANCES:
        ws.part_o.view(torch.int32).fill_(-1)
        ws.part_ml.view(torch.int32).fill_(-1)
        out = run(table, kv_lens, q, prefetch=prefetch).clone()
        torch.cuda.synchronize()
        differing[prefetch] = (int((bits(out) != bits(ref)).sum()),
                               int((ws.part_o[:npo].view(torch.int32) != ref_po.view(torch.int32)).sum())
                               + int((ws.part_ml[:npm].view(torch.int32) != ref_pm.view(torch.int32)).sum()))
        assert counters_zero(), f"prefetch {prefetch}: counters left non-zero"
    print(f"{name}: (output elements, partial words) differing from S6a's form by prefetch: {differing}; "
          f"non-finite {int((~torch.isfinite(ref.float())).sum())}")
    assert all(d == (0, 0) for d in differing.values()), differing
    assert int(ws.err.item()) == 0


def test_the_counters_are_zero_after_every_launch():
    """Launches of changing batch, capacity and mode back to back with no reset in between: every output equals the
    same call made first on a fresh workspace (so no launch saw a stale counter), and the counters end at zero."""
    fresh = module.make_workspace("cuda")
    ws = state()["ws"]
    calls = [(32, "served", 142076, module.MAX_BLOCKS, 0, 2), (16, "uniform", 8192, 256, 0, 0),
             (17, "random", 147456, module.MAX_BLOCKS, 1, 2), (1, "uniform", 141632, module.MAX_BLOCKS, 0, 0),
             (32, "uniform", 141632, 4426, 1, 0), (24, "edges", 147456, module.MAX_BLOCKS, 0, 2)]
    for i, (batch, kind, kv, cap, mode, prefetch) in enumerate(calls):
        table, kv_lens, q = case(batch, lengths_of(batch, kind, kv), seed=53 + i, nbcap=cap)
        chained = run(table, kv_lens, q, mode=mode, prefetch=prefetch).clone()
        st = state()
        alone = torch.empty_like(chained)
        op(st["pool"], table, kv_lens, q, alone, st["learned"].tables, fresh, LAYER_K_PAGE * module.PAGE_BYTES,
           module.COLOCATED_VOFF, module.PAGE_BYTES, cap, SM_SCALE, mode, prefetch)
        torch.cuda.synchronize()
        assert torch.equal(bits(chained), bits(alone)), f"call {i}"
        assert counters_zero(ws) and counters_zero(fresh), f"call {i}: counters left non-zero"


@pytest.mark.parametrize("prefetch", module.PREFETCH_DISTANCES)
def test_repeats_modes_and_a_wrong_sm_table_are_bitwise_equal(prefetch):
    lengths = lengths_of(32, "served", 142076)
    table, kv_lens, q = case(32, lengths, seed=11)
    first = run(table, kv_lens, q, prefetch=prefetch).clone()
    again = run(table, kv_lens, q, prefetch=prefetch).clone()
    agnostic = run(table, kv_lens, q, mode=1, prefetch=prefetch).clone()
    other = run(table, kv_lens, q, prefetch=2 - prefetch).clone()
    good = state()["learned"].tables
    swapped = module.DieTables(par=good.par, dtab=good.dtab ^ 1, base=good.base, nbytes=good.nbytes)
    inverted = module.DieTables(par=good.par ^ 1, dtab=good.dtab, base=good.base, nbytes=good.nbytes)
    wrong_sm = run(table, kv_lens, q, tables=swapped, prefetch=prefetch).clone()
    wrong_page = run(table, kv_lens, q, tables=inverted, prefetch=prefetch).clone()
    torch.cuda.synchronize()
    differing = {name: int((bits(first) != bits(o)).sum())
                 for name, o in (("again", again), ("agnostic", agnostic), ("other_prefetch", other),
                                 ("wrong_sm", wrong_sm), ("wrong_page", wrong_page))}
    regrouped, _ = rel_l2(wrong_page, first.double())
    print(f"prefetch {prefetch}: differing elements vs the first call: {differing}; inverted page parity rel-L2 "
          f"{regrouped:.3e}")
    assert differing["again"] == differing["agnostic"] == differing["other_prefetch"] == differing["wrong_sm"] == 0
    assert regrouped <= 1e-3 and torch.isfinite(wrong_page.float()).all()
    assert counters_zero()


@pytest.mark.parametrize("prefetch", module.PREFETCH_DISTANCES)
@pytest.mark.parametrize("code", [0x7F, 0xFF])
def test_nan_bytes_in_unwritten_page_tails_change_nothing(code, prefetch):
    lengths = [141632 - 31 * (i % 7) - (i * 13) % 32 for i in range(32)]
    table, kv_lens, q = case(32, lengths, seed=13)
    clean = run(table, kv_lens, q, prefetch=prefetch).clone()
    pool = state()["pool"]
    saved = []
    for r, n in enumerate(lengths):
        used = n % module.PAGE
        if used == 0:
            continue
        entry = int(table[r, (n - 1) // module.PAGE])
        for extra in (0, module.COLOCATED_VOFF):
            page = entry * module.PAGE_BYTES + LAYER_K_PAGE * module.PAGE_BYTES + extra
            view = pool[page: page + module.PAGE_BYTES].view(module.KV_HEADS, module.PAGE, module.HEAD_DIM)
            saved.append((view, used, view[:, used:].clone()))
            view[:, used:] = code
    try:
        poisoned = run(table, kv_lens, q, prefetch=prefetch).clone()
        torch.cuda.synchronize()
        print(f"code 0x{code:02X}, prefetch {prefetch}: {len(saved)} tails planted, "
              f"{int((~torch.isfinite(poisoned.float())).sum())} non-finite")
        assert torch.equal(bits(clean), bits(poisoned))
    finally:
        for view, used, data in saved:
            view[:, used:] = data
        torch.cuda.synchronize()


@pytest.mark.parametrize("prefetch", module.PREFETCH_DISTANCES)
def test_graph_replay_with_changing_inputs_is_bitwise_eager(prefetch):
    """One captured launch (one kernel node, no memset node) replayed 8 times with alternating inputs at the captured
    addresses: each replay bitwise the eager call (the counters it left zero carry over from replay to replay)."""
    lens_a = lengths_of(32, "uniform", 141632)
    lens_b = [141632 - 31 * (i % 7) - (i * 13) % 32 for i in range(32)]
    table, _, q_a = case(32, lens_a, seed=17)
    _, _, q_b = case(32, lens_a, seed=19)
    kv_a = torch.tensor(lens_a, dtype=torch.int32, device="cuda")
    kv_b = torch.tensor(lens_b, dtype=torch.int32, device="cuda")
    want = {"a": run(table, kv_a, q_a, prefetch=prefetch).clone(), "b": run(table, kv_b, q_b, prefetch=prefetch).clone()}
    q_buf, kv_buf = q_a.clone(), kv_a.clone()
    out = torch.empty_like(want["a"])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(table, kv_buf, q_buf, out=out, prefetch=prefetch)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    graph.enable_debug_mode()
    with torch.cuda.graph(graph):
        run(table, kv_buf, q_buf, out=out, prefetch=prefetch)
    nodes = _graph_node_kinds(graph)
    print(f"prefetch {prefetch}: node kinds of one captured launch: {nodes}")
    assert nodes.get("KERNEL") == 1 and not nodes.get("MEMSET"), nodes
    for i in range(8):
        tag = "ab"[i % 2]
        q_buf.copy_(q_a if tag == "a" else q_b)
        kv_buf.copy_(kv_a if tag == "a" else kv_b)
        out.fill_(-1.0)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(bits(out), bits(want[tag])), f"replay {i}"
    assert counters_zero()


def _graph_node_kinds(graph) -> dict:
    """{node type: count} of a captured torch graph in debug mode, from CUDA's DOT dump (cudaGraphDebugDotPrint: each
    node's label starts with its type, KERNEL, MEMSET, ...)."""
    import os
    import re
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "graph.dot")
        graph.debug_dump(path)
        text = open(path).read()
    kinds: dict = {}
    for kind in re.findall(r'label="\{\s*([A-Z_]+)', text):
        kinds[kind] = kinds.get(kind, 0) + 1
    assert kinds, f"no node label in the DOT dump: {text[:400]!r}"
    return kinds


@pytest.mark.parametrize("prefetch", module.PREFETCH_DISTANCES)
def test_the_merge_epilogue_waits_for_a_delayed_producer(prefetch):
    """Eagerly and inside a CUDA graph, at about 20 and 100 us of delay (the epilogue is in the attention kernel: no
    PDL edge, so the eager run has the served timing too)."""
    test_lib = libmod.test_library()
    st = state()
    # Capacity = the 4,426 blocks of the lengths (the study's table); request 0's tasks are the first an epilogue draws.
    table, kv_lens, q = case(32, lengths_of(32, "uniform", 141632), seed=23, nbcap=4426)
    want = run(table, kv_lens, q, prefetch=prefetch).clone()
    ws = st["ws"]
    out = torch.empty_like(want)
    args = args_of(table, kv_lens, q, out, prefetch=prefetch)

    def launch(delay, wait):
        ws.part_o.view(torch.int32).fill_(-1)
        ws.part_ml.view(torch.int32).fill_(-1)
        out.fill_(-1.0)
        rc = test_lib.lib.dep8_dielocal_attn_delayed(args, torch.cuda.current_stream().cuda_stream, delay, wait)
        assert rc == 0, test_lib.error()

    results = {}
    for delay in (int(20e-6 * 2.4e9), int(100e-6 * 2.4e9)):  # about 20 / 100 us at the observed 2.4 GHz SM clock
        for wait in (1, 0):
            launch(delay, wait)
            torch.cuda.synchronize()
            results[("eager", delay, wait)] = int((bits(out) != bits(want)).sum())
            assert counters_zero(), f"counters left non-zero after the eager delayed launch {(delay, wait)}"
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                launch(delay, wait)
            graph.replay()
            torch.cuda.synchronize()
            results[("graph", delay, wait)] = int((bits(out) != bits(want)).sum())
            assert counters_zero(), f"counters left non-zero after the graph delayed launch {(delay, wait)}"
            del graph
    print(f"prefetch {prefetch}: delayed producer {{(form, cycles, epilogue waits): differing elements}}: {results}")
    assert all(n == 0 for (form, delay, wait), n in results.items() if wait == 1)
    assert any(n > 0 for (form, delay, wait), n in results.items() if wait == 0), \
        "the negative control saw no stale partial: the test has no power"


def test_the_loaded_kernels_are_the_measured_builds():
    lib = state()["lib"]
    assert libmod.check_kernel(lib) is None, (lib.kernel_info(0), lib.kernel_info(1))
    for prefetch, (which, name) in sorted(libmod.KERNELS.items()):
        regs, local, static, max_dyn, optin, threads, sms = lib.kernel_info(which)
        assert threads >= lib.threads and static + lib.dyn_smem <= optin
        assert (regs, local, static) == (96, 0, 2048), (name, regs, local, static)
        print(f"{name} (prefetch {prefetch}): {regs} registers, {local} B local, {static} B static + {lib.dyn_smem} B "
              f"dynamic smem (opt-in {optin}), {sms} SMs; library {lib.path}")


def test_guard_refuses_what_the_kernel_answers_wrongly():
    st = state()
    table, kv_lens, q = case(4, [4096] * 4, seed=29)
    out = torch.empty(4, module.HEADS * module.HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    tables = st["learned"].tables
    good = dict(pool=st["pool"], table=table, kv_lens=kv_lens, q=q, out=out, tables=tables, workspace=st["ws"],
                koff=LAYER_K_PAGE * module.PAGE_BYTES, voff=module.COLOCATED_VOFF, entry_bytes=module.PAGE_BYTES,
                nbcap=table.shape[1], sm_scale=SM_SCALE, mode=0, prefetch=0)
    op.is_valid(**good)
    op.is_valid(**{**good, "prefetch": 2})
    too_long = kv_lens.clone()
    too_long[0] = table.shape[1] * module.PAGE + 1
    other = module.DieTables(par=tables.par, dtab=tables.dtab, base=tables.base + (2 << 20), nbytes=tables.nbytes)
    outside = table.clone()
    outside[1, 0] = (POOL_BYTES // module.PAGE_BYTES)
    short_fm = dataclasses.replace(st["ws"], fm=st["ws"].fm[: module.FM_WAITS + 2 * 4 - 1])
    for change in (dict(kv_lens=too_long), dict(tables=other), dict(q=q.transpose(1, 2)), dict(table=outside),
                   dict(nbcap=module.MAX_BLOCKS + 1), dict(mode=2), dict(koff=4096), dict(prefetch=1),
                   dict(prefetch=4), dict(workspace=short_fm)):
        with pytest.raises(ValueError):
            op.is_valid(**{**good, **change})
    # the library refuses a prefetch distance it does not instantiate (the guard is test-only)
    with pytest.raises(RuntimeError, match="pf must be 0 or 2"):
        op(**{**good, "prefetch": 1})


def test_the_last_slot_of_an_odd_slot_pool_reads_a_defined_page_label():
    """S6a review finding 2. A pool of an odd number of 1 MiB slots ends in a half 2 MiB page: here 6 GiB - 1 MiB of
    the test pool (6,143 slots, 3,071 whole pages), every 7th block of every request in the last slot. The kernel
    labels those blocks with the page-parity table's entry after the learned pages, so the learner's table must hold
    it: the output may not depend on the bytes after the table (0x00 vs 0x01), and flipping that spare entry must
    change the output (power: the entry is read). The guard accepts the learner's tables and refuses a table
    without the spare entry for a block in the half page."""
    st = state()
    view = st["pool"][: POOL_BYTES - SLOT]
    nslots = view.numel() // SLOT
    learned = die_tables.learn(st["lib"], view)
    assert learned.valid, learned.reason
    tables = learned.tables
    n = tables.par.numel()
    buf = torch.zeros(n + 4096, dtype=torch.uint8, device="cuda")
    buf[:n] = tables.par
    held = module.DieTables(par=buf[:n], dtab=tables.dtab, base=tables.base, nbytes=tables.nbytes)
    batch, length = 32, 32768
    nb = length // module.PAGE
    g = torch.Generator(device="cuda").manual_seed(37)
    slots = torch.randint(0, nslots - 1, (batch, nb), generator=g, device="cuda")
    slots[:, ::7] = nslots - 1
    table = (slots * ENTRIES_PER_SLOT).to(torch.int32)
    kv_lens = torch.full((batch,), length, dtype=torch.int32, device="cuda")
    q = torch.randn(batch, module.HEADS, module.HEAD_DIM, generator=g, device="cuda")
    q = (q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True)) * 5.4735).to(torch.bfloat16).contiguous()

    def call():
        out = torch.empty(batch, module.HEADS * module.HEAD_DIM, dtype=torch.bfloat16, device="cuda")
        op(view, table, kv_lens, q, out, held, st["ws"], LAYER_K_PAGE * module.PAGE_BYTES, module.COLOCATED_VOFF,
           module.PAGE_BYTES, nb, SM_SCALE, 0, 0)
        torch.cuda.synchronize()
        return out

    outs = {}
    for byte in (0x00, 0x01):
        buf[n:] = byte
        outs[byte] = call()
    after_table = int((bits(outs[0x00]) != bits(outs[0x01])).sum())
    buf[n:] = 0
    buf[n - 1] ^= 1
    flipped = call()
    buf[n - 1] ^= 1
    last_entry = int((bits(outs[0x00]) != bits(flipped)).sum())
    print(f"{nslots} slots, {tables.nbytes >> 21} learned pages, table entries {n}; output elements changed by the "
          f"bytes after the table: {after_table}; by flipping the table's last entry: {last_entry}")
    assert after_table == 0, f"the bytes after the page-parity table changed {after_table} output elements"
    assert torch.isfinite(outs[0x00].float()).all()
    assert n == (tables.nbytes >> 21) + 1 and int(tables.par[-1]) == die_tables.SPARE_PAGE_LABEL
    assert last_entry > 0, "flipping the spare entry changed nothing: the test has no power"
    args = dict(pool=view, table=table, kv_lens=kv_lens, q=q, out=outs[0x00], tables=held, workspace=st["ws"],
                koff=LAYER_K_PAGE * module.PAGE_BYTES, voff=module.COLOCATED_VOFF, entry_bytes=module.PAGE_BYTES,
                nbcap=nb, sm_scale=SM_SCALE, mode=0, prefetch=0)
    op.is_valid(**args)
    short = module.DieTables(par=buf[: n - 1], dtab=tables.dtab, base=tables.base, nbytes=tables.nbytes)
    with pytest.raises(ValueError, match="page-parity table"):
        op.is_valid(**{**args, "tables": short})


def test_the_die_tables_of_the_test_pool():
    learned = state()["learned"]
    rec = learned.record
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()})
    assert learned.valid, learned.reason
    assert min(rec["sm_die0"], rec["sm_die1"]) >= die_tables.MIN_DIE_SMS


@pytest.mark.parametrize("prefetch", module.PREFETCH_DISTANCES)
def test_the_boot_check_passes_and_a_wrong_table_is_declined(prefetch):
    """Negative controls of the boot check on a pool the self-test can time (>= 16 GiB), with either prefetch."""
    lib = state()["lib"]
    pool = _aligned(die_tables.MIN_POOL_BYTES)
    _fill(pool, 31)
    ws = state()["ws"]
    k_pages = [8 * (i // 4) + i % 4 for i in range(16)]
    verdict = die_tables.learn_and_validate(lib, pool, SLOT, k_pages, SM_SCALE, ws, prefetch)
    print(f"boot check (prefetch {prefetch}): valid {verdict.valid} {verdict.reason!r} {verdict.record}")
    assert verdict.valid, verdict.reason
    good = verdict.tables
    for name, bad in (
        ("inverted page parity", module.DieTables(par=good.par ^ 1, dtab=good.dtab, base=good.base, nbytes=good.nbytes)),
        ("swapped SM table", module.DieTables(par=good.par, dtab=good.dtab ^ 1, base=good.base, nbytes=good.nbytes)),
    ):
        declined = die_tables.validate(lib, pool, bad, verdict.record, SLOT, k_pages, SM_SCALE, ws, prefetch)
        print(f"{name}: valid {declined.valid} {declined.reason!r}")
        assert not declined.valid
