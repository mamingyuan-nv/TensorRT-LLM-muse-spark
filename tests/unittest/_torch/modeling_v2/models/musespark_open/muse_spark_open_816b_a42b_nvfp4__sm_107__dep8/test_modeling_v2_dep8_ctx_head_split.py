"""dep8 ctx lever ``ctx_head_split`` (kernels/head_split; HEAD_OFFLOAD.md sections 9-10).

CPU: the sink accepts every plan the executor's build_plan makes with it (random rows), refuses the contract breaches by
kind, and every rank derives the same offsets (an owner's push offsets are its helpers' receive offsets).
GPU (one device): the helper library's gather / copy / flag kernels, and a loop-back of the whole owner + helper path --
two runtimes (ranks 0 and 1) sharing local buffers in place of the fabric -- whose assembled O is bitwise the unsplit
FUSE call over a scattered pool.
"""

from __future__ import annotations

import collections
import random
import zlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.head_split import (  # noqa: E501
    runtime as hs_runtime,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.head_split import (  # noqa: E501
    sink as hs_sink,
)
from tensorrt_llm._torch.pyexecutor.head_split_plan import Chunk, HeadSplitPlan, Share, build_plan, plan_digest, rank_row

WORLD = 8


def _sink(rank=0, **kw):
    return hs_sink.HeadSplitSink(rank, WORLD, lambda q, kv: True, **kw)


def _plan(step, chunks, shares):
    chunks, shares = tuple(chunks), tuple(shares)
    return HeadSplitPlan(step, chunks, shares, plan_digest(step, chunks, shares))


def _rows(rng, sink):
    """Every rank's all-gather row, made by the executor's own rank_row (whatever its field layout) from one synthetic
    forwarded chunk per rank (or none)."""
    rows = []
    for r in range(WORLD):
        d, n = rng.choice([(0, 0), (rng.randrange(0, 700_000), rng.choice([512, 2048, 4096, 8000]))])
        reqs = [] if n == 0 else [SimpleNamespace(py_request_id=1000 + r, context_current_position=d, context_chunk_size=n,
                                                  is_dummy=False)]
        rows.append(rank_row(reqs, sink, True))
    return rows


@pytest.mark.parametrize("seed", range(20))
def test_the_sink_accepts_every_plan_the_executor_builds_with_it(seed):
    rng = random.Random(seed)
    sink = _sink()
    built = 0
    for step in range(1, 30):
        plan = build_plan(step, _rows(rng, sink), sink)
        sink.set_plan(plan)
        assert not sink.refusals, sink.refusals
        if plan is not None:
            built += 1
            assert sink.role is not None and sink.role.step == step
    assert sink.plans == built


def test_every_rank_derives_the_same_offsets():
    c = [Chunk(0, 7, 300_000, 2048), Chunk(3, 9, 200_000, 4096)]
    s = [Share(0, 7, 5, 14), Share(0, 7, 6, 12), Share(3, 9, 5, 14), Share(3, 9, 7, 12)]
    plan = _plan(4, c, s)
    roles = {r: hs_sink.role_of(plan, r) for r in range(WORLD)}
    for r, role in roles.items():
        for o in role.outgoing:
            inc = [i for i in roles[o.helper].incoming if i.owner == r and i.first_kv_head == o.first_kv_head]
            assert len(inc) == 1 and inc[0].rx_offset == o.rx_offset and inc[0].o_offset == o.o_offset
    # helper 5 receives from two owners: back to back, 4 KiB aligned, inside the cap
    inc5 = roles[5].incoming
    assert [i.owner for i in inc5] == [0, 3]
    assert inc5[1].rx_offset == hs_sink.share_rx_bytes(2048, 300_000) and inc5[1].rx_offset % 4096 == 0
    assert roles[0].kept_heads == 12 and roles[0].chunk == (7, 300_000, 2048)
    assert roles[1].chunk is None and roles[1].outgoing == () and roles[1].incoming == ()


@pytest.mark.parametrize("plan,kind", [
    (_plan(1, [Chunk(0, 1, 1000, 512)], [Share(0, 2, 1, 14)]), "orphan share"),
    (_plan(1, [Chunk(0, 1, 1000, 512)], [Share(0, 1, 0, 14)]), "bad helper"),
    (_plan(1, [Chunk(0, 1, 1000, 512)], [Share(0, 1, 1, 13)]), "bad heads"),
    (_plan(1, [Chunk(0, 1, 1000, 512)], [Share(0, 1, 1, 12)]), "head map"),
    (_plan(1, [Chunk(0, 1, 1000, 512), Chunk(0, 2, 1000, 512)], [Share(0, 1, 1, 14)]), "multi-chunk owner"),
    (_plan(1, [Chunk(0, 1, 2_500_000, 512)], [Share(0, 1, 1, 14)]), "rx cap"),
    (_plan(1, [Chunk(0, 1, 1_000_000, 512)], [Share(0, 1, h, 14 - 2 * (h - 1)) for h in range(1, 8)]), "staging cap"),
    (_plan(1, [Chunk(0, 1, 1000, 512)], [Share(0, 1, 1, 14), Share(0, 1, 1, 12)]), "duplicate helper"),
    (_plan(1, [Chunk(0, 1, 1000, 512), Chunk(1, 2, 1000, 512)], [Share(0, 1, 1, 14), Share(1, 2, 2, 14)]), "owner also helper"),
])
def test_a_plan_breaking_the_contract_is_refused_by_kind(plan, kind):
    sink = _sink()
    sink.set_plan(plan)
    assert sink.role is None and list(sink.refusals) == [kind]
    sink.set_plan(plan)
    assert sink.refusals[kind] == 2


def test_the_sink_reports_the_sizes_the_executor_caps_with():
    sink = _sink()
    assert sink.share_kv_bytes(512, 1000) == hs_sink.share_kv_bytes(512, 1000) == 2 * 48 * 4096
    assert sink.o_bytes(512) == 512 * 2048 and sink.o_bytes(100) == 50 * 4096
    assert sink.stg_cap == hs_sink.STG_CAP and sink.o_cap == hs_sink.O_CAP


def test_no_plan_clears_the_role():
    sink = _sink()
    sink.set_plan(_plan(1, [Chunk(0, 1, 1000, 512)], [Share(0, 1, 1, 14)]))
    assert sink.role is not None
    sink.set_plan(None)
    assert sink.role is None


def test_pure_context_and_empty_calls_never_take_fuse():
    seen = []
    sink = hs_sink.HeadSplitSink(0, WORLD, lambda q, kv: seen.append((q, kv)) or True)
    assert sink.fuse_takes((512,), (1512,), False) is False
    assert sink.fuse_takes((), (), True) is False
    assert sink.fuse_takes((512, 64), (1512, 64), True) is True and seen == [((512, 64), (1512, 64))]


def test_fuse_ratio_is_optional_and_passes_int_lengths():
    """The sink's fuse_ratio (r8b's plan contract): 1.0 without a ratio function; else the function's value on int tuples."""
    assert _sink().fuse_ratio((4096,), (104096,)) == 1.0
    seen = []
    sink = hs_sink.HeadSplitSink(0, WORLD, lambda q, kv: True, fuse_ratio=lambda q, kv: seen.append((q, kv)) or 1.02)
    assert sink.fuse_ratio([2048.0, 8192], (62048, 73728)) == 1.02
    assert seen == [((2048, 8192), (62048, 73728))]



def test_the_sink_charges_the_kernel_a_split_owner_will_run_by_kept_count():
    """A+ (r25c, main 11-14): the plan charges a split owner the kernel it will run, keyed by the candidate's kept count.
    With mi_head_split armed and MI taking the call, the certified kept counts (OWNER_KEPT = 2 .. 12, A4 / A5) run MI
    (ratio 1.0) and K = 14 runs FUSE (the call's FUSE ratio, which stays FUSE's term over MI's); without A+, below MI's
    domain, or where MI declines the call, every K is FUSE's."""
    import torch

    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        context_mi_fmha as mi_lever,
        head_split as hs_pkg,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_fuse_fmha import (  # noqa: E501
        route as fuse_route,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_mi_fmha import (  # noqa: E501
        plan as mi_plan,
    )
    from tensorrt_llm._torch.pyexecutor.head_split_plan import RATIO_SCALE, owner_ratio, rank_row

    assert mi_lever.OWNER_KEPT == (2, 4, 6, 8, 10, 12)
    mask = mi_lever.owner_kept_mask()
    assert mask == sum(1 << (k // 2) for k in (2, 4, 6, 8, 10, 12)) and not (mask >> 7) & 1
    q, kv = (2048,), (67584,)
    bound = SimpleNamespace(plan=mi_plan.plan_context_fmha(list(q), list(kv), num_ctas=152, num_heads=128, num_kv_heads=16,
                                                           device=torch.device("cpu")))
    fuse = SimpleNamespace(sms=152, mma_k=32, sm=103)
    mi = SimpleNamespace(aplus=True, sm=103, decide=lambda *a: bound)
    route = SimpleNamespace(fuse=fuse, mi=mi)
    fuse_over_mi = fuse_route.fuse_us(q, kv, 152, 32, 103) / mi_lever.mi_us(bound.plan, 103)
    assert hs_pkg.call_kept_ratio(route, q, kv) == (1.0, mask)
    assert hs_pkg.call_fuse_ratio(route, q, kv) == fuse_over_mi != 1.0          # K = 14 pays FUSE, A+ or not
    assert hs_pkg.call_kept_ratio(route, (16,), (4096,)) == (1.0, 0)            # a chunk below MI's domain: FUSE
    assert hs_pkg.call_kept_ratio(SimpleNamespace(fuse=fuse, mi=SimpleNamespace(aplus=True, sm=103, decide=lambda *a: None)),
                                  q, kv) == (1.0, 0)                              # MI declines the call: FUSE
    assert hs_pkg.call_kept_ratio(SimpleNamespace(fuse=fuse, mi=SimpleNamespace(aplus=False, sm=103, decide=lambda *a: bound)),
                                  q, kv) == (1.0, 0)                              # A+ not armed
    assert hs_pkg.call_kept_ratio(SimpleNamespace(fuse=fuse, mi=None), q, kv) == (1.0, 0)
    sink = hs_sink.HeadSplitSink(0, WORLD, lambda a, b: True, fuse_ratio=lambda a, b: hs_pkg.call_fuse_ratio(route, a, b),
                                 kept_ratio=lambda a, b: hs_pkg.call_kept_ratio(route, a, b))
    assert _sink().kept_ratio(q, kv) == (1.0, 0)
    row = rank_row([SimpleNamespace(py_request_id=7, context_current_position=65536, context_chunk_size=2048,
                                    is_dummy=False)], sink, True)
    assert row[10:] == (int(round(RATIO_SCALE * fuse_over_mi)), RATIO_SCALE, mask)
    assert owner_ratio(row, 14) == int(round(RATIO_SCALE * fuse_over_mi)) / RATIO_SCALE
    assert all(owner_ratio(row, k) == 1.0 for k in mi_lever.OWNER_KEPT)
    kernel = SimpleNamespace(aplus=True, aplus_counts=collections.Counter(), _aplus_first=set(), _aplus_next=1e18,
                             decide=lambda *a: bound)
    assert mi_lever.decide_owner(kernel, q, kv, 2048, 0, 14, 32, lambda: 0.0) is None
    assert kernel.aplus_counts == {"owner_fuse:kept_14": 1}

def test_tokens_and_parity_credits():
    tok = hs_runtime.HeadSplitRuntime.token
    assert tok(0, 0) == 1 and tok(1, 0) == 17 and tok(1, 15) == 32
    rt = SimpleNamespace(last_accepted_step=None, token=tok)
    credit = hs_runtime.HeadSplitRuntime._credit
    assert credit(rt, 5, 0) == 0 and credit(rt, 5, 1) == 0          # no earlier use of either parity
    assert credit(rt, 5, 2) == tok(5, 0) and credit(rt, 5, 15) == tok(5, 13)
    rt.last_accepted_step = 3
    assert credit(rt, 5, 0) == tok(3, 14) and credit(rt, 5, 1) == tok(3, 15)


class _Stream:
    """A recorded stream: its enqueued work goes to the shared log as (stream, op, detail)."""

    def __init__(self, name, log, ident):
        self.name, self.log, self.cuda_stream = name, log, ident

    def wait_stream(self, other):
        self.log.append((self.name, "wait_stream", other.name))


class _Lib:
    def __init__(self, log, streams):
        self.log, self.by_id = log, {s.cuda_stream: s.name for s in streams}

    def call(self, name, *args):
        self.log.append((self.by_id[args[-1]], name, args[-2] if name == "dep8_hs_flag_write" else None))


@pytest.mark.parametrize("helpers", [1, 3])
def test_the_owner_compute_stream_waits_for_every_data_flag_before_its_fuse(helpers, monkeypatch):
    """Recorded schedule of owner_push (CPU): after the gather (pk) and every share's copies and data-flag write (ce), the
    compute stream waits for ce -- so the kept-heads FUSE, launched next on the compute stream, cannot hold the SMs while a
    data-flag kernel is still queued (it would get none until FUSE's CTAs retire: the helpers' flags landed at the end of
    the owner's FUSE in the 1758163 / 1769803 traces)."""
    log = []
    cur, pk, ce = _Stream("compute", log, 101), _Stream("pk", log, 102), _Stream("ce", log, 103)
    sk = hs_sink.HeadSplitSink(0, WORLD, lambda q, kv: True)
    d, n = 131_072, 2048
    plan = _plan(5, [Chunk(0, 77, d, n)], [Share(0, 77, h, 14 - 2 * (h - 1)) for h in range(1, helpers + 1)])
    sk.set_plan(plan)
    role = sk.role
    assert role is not None and len(role.outgoing) == helpers, sk.refusals
    rt = object.__new__(hs_runtime.HeadSplitRuntime)
    rt.sink, rt.rank, rt.world, rt.wait_mode = sk, 0, WORLD, 0
    rt.lib, rt.pk, rt.ce = _Lib(log, (cur, pk, ce)), pk, ce
    rt.staging = torch.zeros(8, dtype=torch.uint8)
    rt.rx = [torch.zeros(8, dtype=torch.uint8) for _ in range(WORLD)]
    rt.fl = [torch.zeros(8, dtype=torch.uint8) for _ in range(WORLD)]
    rt._local, rt._cache, rt.last_accepted_step = hs_runtime.threading.local(), {}, None
    rt.counters = {"split_layers_owner": 0, "pushed_bytes": 0}
    rt._heads = lambda firsts: torch.tensor(firsts, dtype=torch.int32)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: cur)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
    pages = -(-(d + n) // 32)
    block_tables = torch.arange(2 * pages, dtype=torch.int32).view(1, 2, pages)
    q = torch.zeros(n, 128, 64, dtype=torch.uint8)
    call = hs_runtime.OwnerCall(gidx=3, index=0, row0=0, new_len=n, kv_len=d + n)
    rt.owner_push(role, call, torch.zeros(4, dtype=torch.uint8), block_tables, q, torch.ones(2), torch.ones(1), 32)
    writes = [i for i, e in enumerate(log) if e[1] == "dep8_hs_flag_write"]
    assert len(writes) == helpers and all(log[i][0] == "ce" for i in writes)
    assert all(log[i][2] == rt.token(5, 3) for i in writes)
    gather = [i for i, e in enumerate(log) if e[1] == "dep8_hs_gather"]
    assert len(gather) == 1 and log[gather[0]][0] == "pk"
    waits = [i for i, e in enumerate(log) if e == ("compute", "wait_stream", "ce")]
    assert waits and waits[-1] > writes[-1], log
    # nothing is enqueued on the compute stream between that wait and the end of owner_push: the next compute op is the FUSE
    assert all(e[0] != "compute" for e in log[waits[-1] + 1:]), log


# ------------------------------------------------------------------------------------------------------------ GPU

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@gpu
def test_library_gather_copy_and_flags_are_exact():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention._head_split.library import (  # noqa: E501
        library,
    )

    lib = library()
    g = torch.Generator(device="cuda").manual_seed(1)
    pool = torch.randint(0, 256, (64 * 32768,), dtype=torch.uint8, device="cuda", generator=g)
    sub = torch.tensor(random.Random(2).sample(range(64), 40), dtype=torch.int32, device="cuda")
    heads = torch.tensor([4, 10, 14], dtype=torch.int32, device="cuda")
    stride = 40 * 4096
    dst = torch.zeros(3 * stride, dtype=torch.uint8, device="cuda")
    s = torch.cuda.current_stream().cuda_stream
    lib.call("dep8_hs_gather", dst.data_ptr(), stride, pool.data_ptr(), sub.data_ptr(), heads.data_ptr(), 40, 3, 8, s)
    pv = pool.view(64, 16, 2048)
    ref = torch.stack([pv[sub.long(), h:h + 2].reshape(-1) for h in (4, 10, 14)]).reshape(-1)
    assert torch.equal(dst, ref)
    out = torch.zeros(40 * 1024, dtype=torch.uint8, device="cuda")
    lib.call("dep8_hs_copy2d", out.data_ptr(), 1024, pool.data_ptr() + 512, 8192, 1024, 40, s)
    assert torch.equal(out.view(40, 1024), pool[: 40 * 8192].view(40, 8192)[:, 512:1536])
    word = torch.zeros(4, dtype=torch.int32, device="cuda")
    lib.call("dep8_hs_flag_write", word.data_ptr() + 4, 7, s)
    for mode in (0, 1):
        lib.call("dep8_hs_flag_wait", word.data_ptr() + 4, 7, mode, s)
    torch.cuda.synchronize()
    assert word.tolist() == [0, 7, 0, 0]


#: (first request, split request) as (new, prefix): the original small case, and calls the sm103 cost model declines that
#: a split owner now runs on FUSE (GEN r12, A' 1758163 / 1758203: prefix 32 k-250 k, chunks 2 k-8 k, multi-request calls).
LOOP_BACK_CASES = [((256, 3_000), (512, 20_000)), ((2048, 60_000), (8192, 65_536)), ((4096, 100_000), (4096, 100_000)),
                   ((2048, 32_768), (4096, 131_072))]


def test_fuse_eligibility_is_not_the_cost_model():
    """The plan's fuse_ok is FUSE eligibility (GEN r12): calls the cost model keeps on the context kernel are eligible (the
    owner's call is forced onto FUSE); empty chunks, KV shorter than the chunk or mismatched tuples are not."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        head_split as hs,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_fuse_fmha import (  # noqa: E501
        route as fuse_route,
    )

    # calls the sm103 cost model (r15c refit) keeps on the context kernel: fresh and shallow long chunks
    for (na, da), (n, d) in [((2048, 0), (2048, 0)), ((4096, 0), (4096, 0)), ((2048, 0), (2048, 4096))]:
        q, kv = (na, n), (na + da, n + d)
        assert not fuse_route.prefers_fuse(q, kv, 152, 32, 103), (q, kv)
        assert hs.fuse_eligible(q, kv)
    assert hs.fuse_eligible((8192,), (8192,))
    assert not hs.fuse_eligible((), ())
    assert not hs.fuse_eligible((0, 512), (10, 1024))
    assert not hs.fuse_eligible((512,), (511,))
    assert not hs.fuse_eligible((512, 64), (1024,))


@gpu
@pytest.mark.parametrize("first, split", LOOP_BACK_CASES, ids=lambda c: f"{c[0]}@{c[1]}")
def test_loop_back_owner_and_helper_is_bitwise_the_unsplit_call(first, split):
    """Ranks 0 (owner) and 1 (helper) on one device, built under the engine's MetaInitMode (the served construction):
    owner 0's call = a first request then the plan's split one (call index 1, rows after the first), one share (heads
    14-15) to helper 1; 4 global layers with every rank freeing its parity, so the layer 2 / 3 pushes wait on the helper's
    credits. The caps hold one share of the split request (the served ones hold up to RX_CAP / O_CAP / STG_CAP)."""
    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention.context_fuse_fmha import (  # noqa: E501
        context_fuse_fmha,
        tables,
    )

    cap = torch.cuda.get_device_capability()
    if cap not in ((10, 3), (10, 7)):
        pytest.skip("FUSE builds for sm_103a / sm_107a only")
    import sys
    import pathlib

    sys.path.insert(0, str(pathlib.Path(__file__).parent / "ops" / "attention"))
    from _decode_cases import pool as make_pool

    mma_k = 32
    (na, da), (n, d) = first, split
    scale = 64 ** -0.5 * 1.4426950408889634
    bmm1 = torch.tensor([64 ** -0.5 / scale, 1.0], dtype=torch.float32, device="cuda")
    bmm2 = torch.ones(1, dtype=torch.float32, device="cuda")
    reqs_h, units_h = tables([na, n], [da + na, d + n])
    reqs, units = reqs_h.cuda(), units_h.cuda()

    rx_cap = max(32 << 20, hs_sink._align(hs_sink.share_rx_bytes(n, d)))
    o_cap = max(8 << 20, 2 * hs_sink._align(hs_sink.share_o_bytes(n)))
    stg_cap = max(64 << 20, hs_sink._align(hs_sink.share_kv_bytes(n, d)))
    rx = torch.zeros(2, 2 * rx_cap, dtype=torch.uint8, device="cuda")
    ox = torch.zeros(2, 2 * o_cap, dtype=torch.uint8, device="cuda")
    fl = torch.zeros(2, 4 * hs_runtime.FLAG_WORDS, dtype=torch.uint8, device="cuda")
    plan = _plan(3, [Chunk(0, 77, d, n)], [Share(0, 77, 1, 14)])
    rts = []
    for r in (0, 1):
        sk = hs_sink.HeadSplitSink(r, 2, lambda a, b: True, rx_cap=rx_cap, o_cap=o_cap, stg_cap=stg_cap)
        with MetaInitMode():
            rt = hs_runtime.HeadSplitRuntime(sk, SimpleNamespace(tp_rank=r, tp_size=2), context_fuse_fmha, range(1, 62, 4),
                                             buffers=(rx, ox, fl))
        assert not rt.staging.is_meta
        rt.mma_k_of = lambda: mma_k
        rts.append(rt)
    owner, helper = rts
    side = torch.cuda.Stream()
    cache = {}
    for gidx in range(4):
        for rt in rts:
            rt.sink.set_plan(plan)
        role0, role1 = owner.sink.role, helper.sink.role
        halves, bt, _ = make_pool(2, [da + na, d + n], seed=100 + gidx)
        g = torch.Generator(device="cuda").manual_seed(gidx)
        q = ((torch.randn(na + n, 128, 64, device="cuda", generator=g) * 2.0).float() * scale).clamp(-448, 448)
        q = q.to(torch.float8_e4m3fn).contiguous()
        ref = torch.full((na + n, 8192), float("nan"), dtype=torch.bfloat16, device="cuda")
        context_fuse_fmha(q=q, kv_pool=halves, block_tables=bt, reqs=reqs, units=units, bmm1=bmm1, bmm2=bmm2, out=ref,
                          mma_k=mma_k)
        call = hs_runtime.OwnerCall(gidx=gidx, index=1, row0=na, new_len=n, kv_len=d + n)
        rows = torch.full_like(ref, float("nan"))
        owner.owner_push(role0, call, halves, bt, q, bmm1, bmm2, mma_k)
        # odd layers: the kept units in the kernel's balanced order (BoundFuse.order), even: request-major -- same bits
        from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_fuse_fmha import (  # noqa: E501
            route as fuse_route,
        )

        sm = 10 * cap[0] + cap[1]
        order = (lambda u: fuse_route.order_units(reqs_h, u, 152, mma_k, sm)) if gidx & 1 else None
        kept = owner.owner_units(units_h, call, role0.kept_heads, cache if order is None else {}, order)
        assert int(((kept[:, 0] == 1) & (kept[:, 1] >= 14)).sum()) == 0
        assert kept.shape[0] == units_h.shape[0] - 2 * (n // 32)
        plain = units_h[~((units_h[:, 0] == 1) & (units_h[:, 1] >= 14))]
        assert sorted(map(tuple, kept.cpu().tolist())) == sorted(map(tuple, plain.tolist()))
        if order is not None:
            assert torch.equal(kept.cpu(), fuse_route.order_units(reqs_h, plain, 152, mma_k, sm))
        context_fuse_fmha(q=q, kv_pool=halves, block_tables=bt, reqs=reqs, units=kept, bmm1=bmm1, bmm2=bmm2, out=rows,
                          mma_k=mma_k)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            helper.helper_run(role1, gidx)
            helper.parity_free(role1, gidx)
        owner.owner_collect(role0, call, rows)
        owner.parity_free(role0, gidx)
        torch.cuda.synchronize()
        assert torch.equal(rows.view(torch.int16), ref.view(torch.int16)), f"layer {gidx}"


@gpu
@pytest.mark.parametrize("mode", ["owner_fuse_k14", "owner_mi_patched"])
@pytest.mark.parametrize("first, split", LOOP_BACK_CASES, ids=lambda c: f"{c[0]}@{c[1]}")
def test_loop_back_aplus(first, split, mode, monkeypatch):
    """A+ (ctx lever ``mi_head_split``, r25c) on the loop-back above (2 ranks: one share, so the owner keeps K = 14).
    ``owner_fuse_k14``, the served path: K = 14 is not a certified form (A4), so ``decide_owner`` refuses it (counted
    ``owner_fuse:kept_14``) and the owner runs FUSE on its kept units as without A+, while the helper's share runs MI:
    the owner's rows are bitwise FUSE's unsplit call, the share's rows bitwise MI's (16, 2) call. ``owner_mi_patched``
    (test-only: OWNER_KEPT patched to include 14, to cover the owner-MI mechanics, which do not depend on K):
    ``install_head_split`` arms each rank's runtime on
    that rank's MiKernel (its own workspace, as in serving: one per rank process; helper form compiled and warmed), built
    under the engine's MetaInitMode; the owner's call goes through ``decide_owner`` and ``BoundMiOwner.attend``
    (push, MI on the kept-head plan, collect) and the helper's share through ``helper_run`` -> ``run_helper``. MI is not
    bitwise to FUSE (class C) and its stream-K cuts depend on the call's whole item list, so the assembled O is checked
    piece by piece against independently built MI calls, bit for bit: the owner's rows (every head of the first request,
    KV heads 0..13 of the split one) = MI on a kept-head plan built here; the split request's heads 112..127 = MI's (16, 2)
    call on the share gathered here from the scattered pool; and the whole O is within a gross-fault guard of MI's
    unsplit call (pooled relative L2 <= 2 %: a wrong head or a lost piece is O(1))."""
    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        context_mi_fmha as mi_lever,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_mi_fmha import (  # noqa: E501
        plan as mi_plan,
    )

    cap = torch.cuda.get_device_capability()
    sm = 10 * cap[0] + cap[1]
    if sm not in mi_lever.SERVED_SMS:
        pytest.skip(f"context_mi_fmha is built and certified for sm{mi_lever.SERVED_SMS}")
    assert mi_lever.OWNER_KEPT == (2, 4, 6, 8, 10, 12)   # the certified forms (A4 1848716, A5 1849137)
    if mode == "owner_mi_patched":
        monkeypatch.setattr(mi_lever, "OWNER_KEPT", mi_lever.OWNER_KEPT + (14,))
    import sys
    import pathlib

    sys.path.insert(0, str(pathlib.Path(__file__).parent / "ops" / "attention"))
    from _decode_cases import pool as make_pool

    mma_k = 32
    (na, da), (n, d) = first, split
    scale = 64 ** -0.5 * 1.4426950408889634
    bmm1 = torch.tensor([64 ** -0.5 / scale, 1.0], dtype=torch.float32, device="cuda")
    bmm2 = torch.ones(1, dtype=torch.float32, device="cuda")
    q_lens, kv_lens = (na, n), (da + na, d + n)
    rx_cap = max(32 << 20, hs_sink._align(hs_sink.share_rx_bytes(n, d)))
    o_cap = max(8 << 20, 2 * hs_sink._align(hs_sink.share_o_bytes(n)))
    stg_cap = max(64 << 20, hs_sink._align(hs_sink.share_kv_bytes(n, d)))
    rx = torch.zeros(2, 2 * rx_cap, dtype=torch.uint8, device="cuda")
    ox = torch.zeros(2, 2 * o_cap, dtype=torch.uint8, device="cuda")
    fl = torch.zeros(2, 4 * hs_runtime.FLAG_WORDS, dtype=torch.uint8, device="cuda")
    plan = _plan(3, [Chunk(0, 77, d, n)], [Share(0, 77, 1, 14)])
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention.context_fuse_fmha import (  # noqa: E501
        context_fuse_fmha,
        tables,
    )

    reqs_h, units_h = tables(list(q_lens), list(kv_lens))
    reqs, units = reqs_h.cuda(), units_h.cuda()
    device = torch.device("cuda", torch.cuda.current_device())
    rts, kernels = [], []
    with MetaInitMode():
        for r in (0, 1):
            kernel = mi_lever.MiKernel(torch.cuda.get_device_properties(device).multi_processor_count, sm, device)
            mi_lever.warm_up(kernel)
            sk = hs_sink.HeadSplitSink(r, 2, lambda a, b: True, rx_cap=rx_cap, o_cap=o_cap, stg_cap=stg_cap)
            rt = hs_runtime.HeadSplitRuntime(sk, SimpleNamespace(tp_rank=r, tp_size=2), context_fuse_fmha, range(1, 62, 4),
                                             buffers=(rx, ox, fl))
            rt.mma_k_of = lambda: mma_k
            assert f"kept K in {list(mi_lever.OWNER_KEPT)}" in mi_lever.install_head_split(kernel, rt)
            rts.append(rt)
            kernels.append(kernel)
    assert all(k.aplus and not k.aplus_counts and not k.workspace.part_o.is_meta for k in kernels)
    owner, helper = rts
    kernel = kernels[0]        # the owner rank's: the reference calls run on its workspace, in stream order before the owner
    monkeypatch.setattr(kernel, "decide", lambda *a: True)   # MI's cost-model gate is the route's, tested on its own
    monkeypatch.setattr(hs_runtime, "ACTIVE", owner)
    side = torch.cuda.Stream()
    pages = -(-(d + n) // 32)
    cbt = torch.zeros(1, 2, pages, dtype=torch.int32, device="cuda")
    cbt[0, 0] = torch.arange(0, 2 * pages, 2, dtype=torch.int32, device="cuda")
    cbt[0, 1] = cbt[0, 0] + 1
    words = torch.cat([bmm1, bmm2])
    for gidx in range(4):
        for rt in rts:
            rt.sink.set_plan(plan)
        role0, role1 = owner.sink.role, helper.sink.role
        assert role0.kept_heads == 14
        halves, bt, _ = make_pool(2, list(kv_lens), seed=100 + gidx)
        g = torch.Generator(device="cuda").manual_seed(gidx)
        q = ((torch.randn(na + n, 128, 64, device="cuda", generator=g) * 2.0).float() * scale).clamp(-448, 448)
        q = q.to(torch.float8_e4m3fn).contiguous()
        cu_q = torch.tensor([0, na, na + n], dtype=torch.int32, device="cuda")
        kv = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")

        def mi_call(qq, pool, table, cu, kvl, p, heads):
            o = torch.full((qq.shape[0], heads, 64), float("nan"), dtype=torch.bfloat16, device="cuda")
            mi_plan.paged_context_fmha_multi_instance(qq, pool, table, cu, kvl, p, words[1:2], words[2:3], o, kernel.workspace)
            return o.view(qq.shape[0], heads * 64)

        unsplit = mi_call(q, halves, bt, cu_q, kv, mi_plan.plan_context_fmha(
            q_lens, kv_lens, num_ctas=kernel.sms, num_heads=128, num_kv_heads=16, device=device), 128)
        kept_ref = mi_call(q, halves, bt, cu_q, kv, mi_plan.plan_context_fmha(
            q_lens, kv_lens, num_ctas=kernel.sms, num_heads=128, num_kv_heads=16, device=device, kept_groups=[32, 28]), 128)
        share = torch.stack([halves[bt[1, 0, :pages].long(), 14:16], halves[bt[1, 1, :pages].long(), 14:16]], dim=1)
        share_ref = mi_call(q[na:, 112:128].contiguous(), share.reshape(2 * pages, 2, 32, 64).contiguous(), cbt,
                            torch.tensor([0, n], dtype=torch.int32, device="cuda"), kv[1:],
                            mi_plan.plan_context_fmha([n], [d + n], num_ctas=kernel.sms, num_heads=16, num_kv_heads=2,
                                                      device=device), 16)
        call = hs_runtime.OwnerCall(gidx=gidx, index=1, row0=na, new_len=n, kv_len=d + n)
        owner.set_owner_call(call)
        bound = mi_lever.decide_owner(kernel, q_lens, kv_lens, na + n, call.index, role0.kept_heads, mma_k, lambda: 0.0)
        rows = torch.full((na + n, 8192), float("nan"), dtype=torch.bfloat16, device="cuda")
        if mode == "owner_mi_patched":
            assert isinstance(bound, mi_lever.BoundMiOwner)
            base = SimpleNamespace(kv_pool=halves, block_tables=bt, bmm2_scale=bmm2)
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):     # the helper's compute stream: waits the owner's data flag, so it may start first
                helper.helper_run(role1, gidx)
                helper.parity_free(role1, gidx)
            bound.attend(None, SimpleNamespace(output=rows), mi_lever.MiPrepared(base=base, q=q, bmm1=bmm1))
            owner_ref = kept_ref
        else:   # the served K = 14 path: the route's forced FUSE owner (BoundFuse.attend: push, kept units, collect)
            assert bound is None
            fuse_ref = torch.full((na + n, 8192), float("nan"), dtype=torch.bfloat16, device="cuda")
            context_fuse_fmha(q=q, kv_pool=halves, block_tables=bt, reqs=reqs, units=units, bmm1=bmm1, bmm2=bmm2,
                              out=fuse_ref, mma_k=mma_k)
            owner.owner_push(role0, call, halves, bt, q, bmm1, bmm2, mma_k)
            kept_units = owner.owner_units(units_h, call, role0.kept_heads, {}, None)
            context_fuse_fmha(q=q, kv_pool=halves, block_tables=bt, reqs=reqs, units=kept_units, bmm1=bmm1, bmm2=bmm2,
                              out=rows, mma_k=mma_k)
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                helper.helper_run(role1, gidx)
                helper.parity_free(role1, gidx)
            owner.owner_collect(role0, call, rows)
            owner_ref = fuse_ref
        owner.set_owner_call(None)
        owner.parity_free(role0, gidx)
        torch.cuda.synchronize()
        i16 = torch.int16
        assert torch.equal(rows[:na].view(i16), owner_ref[:na].view(i16)), f"layer {gidx}: first request"
        assert torch.equal(rows[na:, :112 * 64].view(i16), owner_ref[na:, :112 * 64].view(i16)), f"layer {gidx}: kept heads"
        assert torch.equal(rows[na:, 112 * 64:].view(i16), share_ref.view(i16)), f"layer {gidx}: helper share"
        diff = (rows.float() - unsplit.float()).norm() / unsplit.float().norm()
        assert torch.isfinite(rows).all() and float(diff) <= 0.02, float(diff)
    c0, c1 = kernels[0].aplus_counts, kernels[1].aplus_counts
    want0 = {"owner_mi": 4} if mode == "owner_mi_patched" else {"owner_fuse:kept_14": 4}
    assert dict(c0) == want0 and dict(c1) == {"helper_mi": 4}, (dict(c0), dict(c1))
