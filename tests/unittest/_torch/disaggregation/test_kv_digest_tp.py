"""TRTLLM_DISAGG_KV_DIGEST_DIR, TEP-ctx campaign (v2s8tep): the ``dl`` digest is additive over a tensor-parallel head
split. A generation rank holding all H heads of every HND buffer must see ``dl`` equal (mod 2**64) to the sum of the
``dl`` of the TP context ranks, each holding H / TP heads of every buffer; the legacy ``d`` digest is unchanged."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.disaggregation import transceiver as tc
from tensorrt_llm._torch.disaggregation.base import CacheKind

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="digests read device pools")
_M = 1 << 64


def _table(pool_tensor, entries, num_slots, stride):
    pool = SimpleNamespace(base_address=pool_tensor.data_ptr(), slot_stride_bytes=stride, num_slots=num_slots)
    ent = np.array(entries, dtype=[("local_layer_id", np.uint32), ("offset", np.uint64), ("size", np.uint32)])
    lg = SimpleNamespace(kind=CacheKind.PAGED, pool_group_idx=0, pool_views=[SimpleNamespace(pool_idx=0, buffer_entries=ent)])
    return SimpleNamespace(layer_groups=[lg], pool_groups=[SimpleNamespace(pools=[pool])])


def _pool(layers, heads, bph, slots, data):
    """HND pool: per slot, per layer, K then V buffer of heads x bph bytes; data[slot, layer, kv, head, bph]."""
    buf = heads * bph
    stride = layers * 2 * buf
    t = torch.zeros(slots * stride, dtype=torch.uint8, device="cuda")
    v = t.view(slots, layers, 2, heads, bph)
    v.copy_(data)
    entries = [(l, (l * 2 + k) * buf, buf) for l in range(layers) for k in range(2)]
    return t, _table(t, entries, slots, stride)


@gpu
@pytest.mark.parametrize("tp", [2, 4])
def test_dl_sums_over_tp_ranks_to_the_full_head_digest(tmp_path, tp):
    layers, heads, bph, slots = 3, 8, 64, 6
    g = torch.Generator(device="cuda").manual_seed(tp)
    full = torch.randint(0, 255, (slots, layers, 2, heads, bph), dtype=torch.uint8, device="cuda", generator=g)
    ids = [np.array([4, 1, -1, 3])]  # positional table with a hole
    dig = tc._KvDigest(str(tmp_path), "t", 0)
    keep = []
    gt, gtab = _pool(layers, heads, bph, slots, full)
    keep.append(gt)
    gen = dig.blocks(gtab, ids)[0]
    hs = heads // tp
    tot = None
    for r in range(tp):
        ct, ctab = _pool(layers, hs, bph, slots, full[:, :, :, r * hs:(r + 1) * hs, :].contiguous())
        keep.append(ct)
        c = dig.blocks(ctab, ids, tp=tp, tp_rank=r)[0]
        assert c["ords"] == gen["ords"] and c["tp"] == tp and c["tp_rank"] == r
        tot = c["dl"] if tot is None else [(a + b) for a, b in zip(tot, c["dl"])]
    assert [x % _M for x in tot] == [x % _M for x in gen["dl"]]
    # a single flipped byte on one rank breaks the equality of exactly that block
    ct, ctab = _pool(layers, hs, bph, slots, full[:, :, :, :hs, :].contiguous())
    ct.view(slots, -1)[1, 5] ^= 1
    bad = dig.blocks(ctab, ids, tp=tp, tp_rank=0)[0]["dl"]
    good = dig.blocks(_pool(layers, hs, bph, slots, full[:, :, :, :hs, :].contiguous())[1], ids, tp=tp, tp_rank=0)[0]["dl"]
    diff = [i for i, (a, b) in enumerate(zip(bad, good)) if a % _M != b % _M]
    assert diff == [gen["ords"].index(1)]


@gpu
def test_legacy_d_unchanged_and_dl_equals_own_digest_at_tp1(tmp_path):
    layers, heads, bph, slots = 2, 4, 32, 3
    full = torch.randint(0, 255, (slots, layers, 2, heads, bph), dtype=torch.uint8, device="cuda")
    t, tab = _pool(layers, heads, bph, slots, full)
    dig = tc._KvDigest(str(tmp_path), "t", 0)
    a = dig.blocks(tab, [np.array([0, 2])])[0]
    b = dig.blocks(tab, [np.array([0, 2])], tp=1, tp_rank=0)[0]
    assert a["d"] == b["d"] and a["dl"] == b["dl"] and a["tp"] == 1
