# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dep8 gen levers ``router_pool_overlap_512`` and ``expert_tactic_rows`` (s8glm).

* ``router_pool_overlap_512``: default band 1..128 local rows (class attribute); the lever raises it to 512 on
  every flat MoE layer that runs router_pool_overlap and refuses a model without one; with the band raised,
  129..512-row steps put the router and top-8 on the side stream and their output is bitwise the one-stream
  chain's (eager and replayed in a CUDA graph), while 513 rows and padded steps stay on one stream.
* ``expert_tactic_rows``: parsing of ``MUSESPARK_OPEN_DEP8_EXPERT_TACTIC_ROWS`` (spans, refusals), the lever
  and the value must come together, ``ExpertTactics.tactic`` takes a span's pair inside it and the bucket's
  outside, an empty override set is the shipped table at every dep8 row count, and the load check
  (``check_row_overrides``) refuses a pair the runner does not list or whose tile the one-hop dispatch does not
  write -- the shipped bucket-64 pair (16, 136) itself is unlisted at every bucket-64 row count, so it can never
  be an override -- and accepts a pair the runner lists across the whole span.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    gen_levers,
    moe,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.expert_tactics import (  # noqa: E501
    table,
)

__extra_import_path__ = ["."]
from _moe_stand_in import _hidden, _md, _stand_in  # noqa: E402

ENV = gen_levers.ENV
ROWS_ENV = table.ROW_OVERRIDES_ENV
_DEP8_CALL = dict(
    num_experts=256,
    local_num_experts=32,
    local_expert_offset=0,
    intermediate_size=4096,
    tune_max_num_tokens=8192,
    use_dp=True,
    routing_method_type=0,
    act_type=0,
)
_TILES = (8, 16, 32, 128)
_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="stream placement needs a CUDA device")


def _dflash_config(draft_len=7):
    mode = SimpleNamespace(name="DFLASH")
    return SimpleNamespace(spec_config=SimpleNamespace(spec_dec_mode=mode, max_draft_len=draft_len))


# ------------------------------------------------------------------------------------------ router_pool_overlap_512


def test_overlap_band_defaults_to_128_and_the_large_band_is_512():
    assert moe.Dep8MoE._d8_overlap_max_rows == moe.OVERLAP_MAX_ROWS == 128
    assert moe.OVERLAP_LARGE_MAX_ROWS == 512
    assert "router_pool_overlap_512" in gen_levers.LEVERS
    assert "router_pool_overlap_512" not in dispatch.FAST_PATH_NAMES
    assert "expert_tactic_rows" not in dispatch.FAST_PATH_NAMES


def test_overlap_512_raises_the_band_on_every_overlapping_layer_and_refuses_without_one():
    def layer(overlap):
        m = object.__new__(moe.Dep8MoE)
        m.__dict__["_d8_overlap"] = overlap
        return SimpleNamespace(feed_forward=m)

    with_side = [layer(object()), layer(object())]
    without_side = layer(None)
    text = SimpleNamespace(layers=with_side + [without_side, SimpleNamespace(feed_forward=None)])
    env = {ENV: "router_pool_overlap_512"}
    assert gen_levers.construct_gen_levers(text, _dflash_config(), dispatch.NO_PATHS, env) == ("router_pool_overlap_512",)
    assert [lay.feed_forward._d8_overlap_max_rows for lay in with_side] == [512, 512]
    assert without_side.feed_forward._d8_overlap_max_rows == 128
    with pytest.raises(ValueError, match="no MoE layer runs router_pool_overlap"):
        gen_levers.construct_gen_levers(SimpleNamespace(layers=[without_side]), _dflash_config(), dispatch.NO_PATHS, env)
    # Not named: nothing changes.
    fresh = layer(object())
    gen_levers.construct_gen_levers(SimpleNamespace(layers=[fresh]), _dflash_config(), dispatch.NO_PATHS, {})
    assert fresh.feed_forward._d8_overlap_max_rows == 128


def _streams_of(calls, name):
    return [c[-1] for c in calls if c[0] == name]


@_gpu
@pytest.mark.parametrize("rows", [129, 200, 256, 512])
def test_large_band_overlaps_and_is_bitwise_the_one_stream_chain(rows):
    side = torch.cuda.Stream()
    art = [rows] * 8
    m, calls, _ = _stand_in(art, device="cuda")
    m.__dict__["_d8_overlap"] = side
    m.__dict__["_d8_overlap_max_rows"] = moe.OVERLAP_LARGE_MAX_ROWS
    out = m.forward(_hidden(rows, device="cuda"), _md(art))
    main = torch.cuda.current_stream()
    assert _streams_of(calls, "router") == [side] and _streams_of(calls, "route") == [side]
    assert _streams_of(calls, "pooler") == [main]
    ref_m, ref_calls, _ = _stand_in(art, device="cuda")  # no side stream: the one-stream chain
    ref = ref_m.forward(_hidden(rows, device="cuda"), _md(art))
    torch.cuda.synchronize()
    assert set(_streams_of(ref_calls, "router")) == {main}
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


@_gpu
@pytest.mark.parametrize("art, rows", [([4, 0, 4, 4, 4, 4, 4, 4], 4), ([513] * 8, 513)])
def test_large_band_keeps_padded_and_oversized_steps_on_one_stream(art, rows):
    side = torch.cuda.Stream()
    m, calls, _ = _stand_in(art, device="cuda")
    m.__dict__["_d8_overlap"] = side
    m.__dict__["_d8_overlap_max_rows"] = moe.OVERLAP_LARGE_MAX_ROWS
    m.forward(_hidden(rows, device="cuda"), _md(art))
    main = torch.cuda.current_stream()
    assert set(_streams_of(calls, "router")) == {main}
    assert set(_streams_of(calls, "route")) == {main}


@_gpu
def test_large_band_replays_bitwise_in_a_cuda_graph():
    side = torch.cuda.Stream()
    rows = 200
    art = [rows] * 8
    m, _, _ = _stand_in(art, device="cuda")
    m.__dict__["_d8_overlap"] = side
    m.__dict__["_d8_overlap_max_rows"] = moe.OVERLAP_LARGE_MAX_ROWS
    static_in = _hidden(rows, value=1.0, device="cuda")
    m.forward(static_in, _md(art))
    graph = torch.cuda.CUDAGraph()
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        with torch.cuda.graph(graph, stream=capture_stream):
            static_out = m.forward(static_in, _md(art))
    torch.cuda.current_stream().wait_stream(capture_stream)
    for value in (2.0, -3.0):
        static_in.copy_(_hidden(rows, value=value, device="cuda"))
        graph.replay()
        torch.cuda.synchronize()
        eager_m, _, _ = _stand_in(art, device="cuda")
        eager = eager_m.forward(_hidden(rows, value=value, device="cuda"), _md(art))
        assert torch.equal(static_out.view(torch.int16), eager.view(torch.int16))


# ------------------------------------------------------------------------------------------------ expert_tactic_rows


def test_row_override_parsing_and_refusals():
    assert table.parse_row_overrides("") == ()
    assert table.parse_row_overrides(" 832-1016:128,23 ; 512-600:32,236") == (
        (512, 600, (32, 236)),
        (832, 1016, (128, 23)),
    )
    for bad, match in [
        ("832:128,23", "is not"),
        ("832-1016:128", "is not"),
        ("x-1016:128,23", "is not"),
        ("900-800:128,23", "empty"),
        ("0-8:8,145", "starts below 1"),
        ("512-900:128,23;896-1016:128,23", "overlap"),
    ]:
        with pytest.raises(ValueError, match=match):
            table.parse_row_overrides(bad)


def test_the_lever_and_its_value_come_together():
    assert gen_levers.row_overrides({}) == ()
    assert gen_levers.row_overrides({ENV: "expert_tactic_rows", ROWS_ENV: "832-1016:128,23"}) == ((832, 1016, (128, 23)),)
    with pytest.raises(ValueError, match="needs"):
        gen_levers.row_overrides({ENV: "expert_tactic_rows"})
    with pytest.raises(ValueError, match="without the gen lever"):
        gen_levers.row_overrides({ROWS_ENV: "832-1016:128,23"})
    # construct refuses the value without the lever even when no lever is named
    with pytest.raises(ValueError, match="without the gen lever"):
        gen_levers.construct_gen_levers(SimpleNamespace(layers=[]), _dflash_config(), dispatch.NO_PATHS,
                                        {ROWS_ENV: "832-1016:128,23"})


def test_tactic_takes_the_span_pair_inside_and_the_bucket_pair_outside():
    base = table.ExpertTactics.for_call(_DEP8_CALL, sm=107)  # the sm107 table (for_call defaults to the device's SM)
    over = table.ExpertTactics(rule=base.rule, table=base.table, overrides=((832, 1016, (128, 23)),))
    assert base.tactic(832) == base.tactic(1016) == (16, 136)  # bucket 64
    assert over.tactic(824) == (16, 136)
    assert over.tactic(832) == over.tactic(1016) == (128, 23)
    assert over.tactic(1024) == base.tactic(1024) == (128, 23)  # bucket 128
    # no override: the shipped table at every dep8 row count
    empty = table.ExpertTactics(rule=base.rule, table=base.table, overrides=())
    for rows in range(8, 8 * 8192 + 1, 8):
        assert empty.tactic(rows) == base.tactic(rows)


def test_the_shipped_bucket_64_pair_is_unlisted_so_it_can_never_be_an_override():
    bad = table.check_row_overrides(_DEP8_CALL, 4096, 8, ((512, 1016, (16, 136)),), _TILES)
    assert bad and "not listed by the runner" in bad[0]


def test_an_override_tile_the_dispatch_does_not_write_is_refused():
    runner = table._runner(_DEP8_CALL, 8).get_runner()
    pair = tuple(runner.get_valid_configs(8, 4096, 4096, 32, 832)[0])
    tiles = tuple(t for t in _TILES if t != pair[0]) or (0,)
    bad = table.check_row_overrides(_DEP8_CALL, 4096, 8, ((832, 832, pair),), tiles)
    assert any("is not one of the dispatch's tiles" in b for b in bad)
    assert not any("not listed" in b for b in bad)


def test_a_pair_listed_across_the_span_is_accepted():
    runner = table._runner(_DEP8_CALL, 8).get_runner()
    span = range(832, 1017, 8)
    common = None
    for rows in span:
        listed = {tuple(t) for t in runner.get_valid_configs(8, 4096, 4096, 32, rows)}
        common = listed if common is None else common & listed
    usable = sorted(t for t in common if t[0] in _TILES)
    assert usable, "the runner lists no dispatch-tile pair across 832..1016 rows"
    assert table.check_row_overrides(_DEP8_CALL, 4096, 8, ((832, 1016, usable[0]),), _TILES) == []
