# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dep8 gen levers (``gen_levers``): parsing, the a2a envelope switch, construct-time K1a gating.

GPU-free: the K1a installer is replaced by a recorder; its own tests are
``test_modeling_v2_dep8_global_verify_split_kv.py``.
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    gen_levers,
    layers,
    modeling,
)

ENV = gen_levers.ENV


def _dflash_config(draft_len=7):
    mode = SimpleNamespace(name="DFLASH")
    return SimpleNamespace(spec_config=SimpleNamespace(spec_dec_mode=mode, max_draft_len=draft_len))


def test_unset_or_empty_names_no_lever():
    assert gen_levers.requested({}) == ()
    assert gen_levers.requested({ENV: ""}) == ()
    assert gen_levers.requested({ENV: " , "}) == ()


def test_names_come_back_in_install_order_without_duplicates():
    env = {ENV: " A2A_verify_256 , global_verify_split_kv,a2a_verify_256"}
    assert gen_levers.requested(env) == ("global_verify_split_kv", "a2a_verify_256")
    assert gen_levers.enabled("a2a_verify_256", env) and gen_levers.enabled("global_verify_split_kv", env)


def test_an_unknown_lever_raises():
    with pytest.raises(ValueError, match="not gen levers"):
        gen_levers.requested({ENV: "global_verify_split_kv,k1b"})
    with pytest.raises(ValueError, match="does not exist"):
        gen_levers.enabled("k1b", {})


def test_the_a2a_envelope_is_128_tokens_per_rank_unless_named():
    assert gen_levers.a2a_round_max(256, {}) == 128
    assert gen_levers.a2a_round_max(64, {}) == 64
    assert gen_levers.a2a_round_max(256, {ENV: "a2a_verify_256"}) == 256
    assert gen_levers.a2a_round_max(256, {ENV: "global_verify_split_kv"}) == 128


def test_the_gen_levers_are_no_fast_path_and_in_no_composition():
    for name in gen_levers.LEVERS:
        assert name not in dispatch.FAST_PATH_NAMES
        for paths in modeling.TARGET_PATHS.values():
            assert name not in paths.served
    assert "global_verify_split_kv" not in {name for name, _ in layers.CONSTRUCT_INSTALLERS}


def test_construct_with_no_lever_installs_nothing(monkeypatch):
    calls = []
    monkeypatch.setattr(layers, "install_global_verify_split_kv", lambda *a, **k: calls.append(a))
    assert gen_levers.construct_gen_levers(object(), _dflash_config(), dispatch.NO_PATHS, {}) == ()
    assert gen_levers.construct_gen_levers(object(), _dflash_config(), dispatch.NO_PATHS, {ENV: "a2a_verify_256"}) == ()
    assert calls == []


def test_construct_installs_k1a_on_dflash7_only(monkeypatch):
    calls = []
    monkeypatch.setattr(layers, "install_global_verify_split_kv", lambda model, plan, **kw: calls.append((model, plan)))
    text = object()
    env = {ENV: "global_verify_split_kv"}
    assert gen_levers.construct_gen_levers(text, _dflash_config(), dispatch.NO_PATHS, env) == ("global_verify_split_kv",)
    assert calls == [(text, dispatch.NO_PATHS)]
    for config in (SimpleNamespace(spec_config=None), _dflash_config(3)):
        with pytest.raises(ValueError, match="needs DFlash with 7 drafts"):
            gen_levers.construct_gen_levers(text, config, dispatch.NO_PATHS, env)
    assert len(calls) == 1


def test_construct_installs_the_inplace_drafter_arena_on_dflash7_only(monkeypatch):
    from tensorrt_llm._torch.speculative import dflash as _dflash

    calls = []
    monkeypatch.setattr(_dflash, "set_window_arena_inplace", lambda op, runway, source: calls.append((op, runway, source)))
    env = {ENV: "drafter_arena_inplace"}
    assert gen_levers.construct_gen_levers(object(), _dflash_config(), dispatch.NO_PATHS, env) == ("drafter_arena_inplace",)
    assert len(calls) == 1
    op, runway, source = calls[0]
    assert runway == gen_levers.ARENA_RUNWAY == 256 and "drafter_arena_inplace" in source
    assert type(op).__name__ == "ArenaRelocate"
    for config in (SimpleNamespace(spec_config=None), _dflash_config(3)):
        with pytest.raises(ValueError, match="needs DFlash with 7 drafts"):
            gen_levers.construct_gen_levers(object(), config, dispatch.NO_PATHS, env)
    assert len(calls) == 1


def test_the_engine_hook_is_off_until_installed():
    from tensorrt_llm._torch.speculative import dflash as _dflash

    saved = _dflash._WINDOW_ARENA_INPLACE
    try:
        _dflash._WINDOW_ARENA_INPLACE = None
        assert _dflash.window_arena_inplace() is None
        _dflash.set_window_arena_inplace(lambda *a: None, 3, "t")
        assert _dflash.window_arena_inplace().runway == 3
        with pytest.raises(ValueError, match="runway"):
            _dflash.set_window_arena_inplace(lambda *a: None, 0, "t")
    finally:
        _dflash._WINDOW_ARENA_INPLACE = saved


def test_verify_params_default_parse_and_refuse():
    assert gen_levers.verify_params({}) == {"min_requests": None, "ring": None}
    on = {ENV: "global_verify_split_kv"}
    assert gen_levers.verify_params({**on, gen_levers.MIN_REQUESTS_ENV: "2", gen_levers.RING_ENV: " 20 "}) == {
        "min_requests": 2, "ring": 20}
    for bad, match in (({gen_levers.MIN_REQUESTS_ENV: "1"}, "needs >= 2"), ({gen_levers.RING_ENV: "18"}, "multiple of 4"),
                       ({gen_levers.RING_ENV: "x"}, "not an integer")):
        with pytest.raises(ValueError, match=match):
            gen_levers.verify_params({**on, **bad})
    with pytest.raises(ValueError, match="without the gen lever"):
        gen_levers.verify_params({ENV: "a2a_verify_256", gen_levers.MIN_REQUESTS_ENV: "2"})


def test_construct_passes_min_requests_and_ring(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention import (  # noqa: E501
        multi_request_split_kv as mr,
    )

    calls, rings = [], []
    monkeypatch.setattr(layers, "install_global_verify_split_kv", lambda model, plan, **kw: calls.append(kw))
    monkeypatch.setattr(mr, "configure", lambda sm107_stages=None: rings.append(sm107_stages))
    env = {ENV: "global_verify_split_kv", gen_levers.MIN_REQUESTS_ENV: "2", gen_levers.RING_ENV: "20"}
    gen_levers.construct_gen_levers(object(), _dflash_config(), dispatch.NO_PATHS, env)
    assert calls == [{"min_requests": 2}] and rings == [20]
    gen_levers.construct_gen_levers(object(), _dflash_config(), dispatch.NO_PATHS, {ENV: "global_verify_split_kv"})
    assert calls[-1] == {} and rings == [20], "unset parameters keep the module defaults (no configure call)"


def test_prep_rows_sets_the_switch_on_every_prep_module_and_refuses_without_one():
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import (
        VERIFY_ROW_KERNEL_MIN_ROWS,
    )

    with_op = [SimpleNamespace(self_attn=SimpleNamespace(_d8_prep=object())) for _ in range(3)]
    without = SimpleNamespace(self_attn=SimpleNamespace(_d8_prep=None))
    text = SimpleNamespace(layers=with_op + [without])
    env = {ENV: "prep_rows"}
    assert gen_levers.construct_gen_levers(text, _dflash_config(), dispatch.NO_PATHS, env) == ("prep_rows",)
    assert [l.self_attn._d8_prep_min_rows for l in with_op] == [VERIFY_ROW_KERNEL_MIN_ROWS] * 3
    assert not hasattr(without.self_attn, "_d8_prep_min_rows")
    with pytest.raises(ValueError, match="no attention module runs preattn_prep"):
        gen_levers.construct_gen_levers(SimpleNamespace(layers=[without]), _dflash_config(), dispatch.NO_PATHS, env)


def test_route_fused_sets_both_switches_and_refuses_a_foreign_method():
    def moe(routing):
        return SimpleNamespace(feed_forward=SimpleNamespace(experts=SimpleNamespace(routing_method=routing)))

    methods = [SimpleNamespace(_full_routing_all_batches=False, _full_routing_torch_order=False) for _ in range(2)]
    text = SimpleNamespace(layers=[moe(m) for m in methods] + [SimpleNamespace(feed_forward=None)])
    env = {ENV: "route_fused"}
    assert gen_levers.construct_gen_levers(text, _dflash_config(), dispatch.NO_PATHS, env) == ("route_fused",)
    assert all(m._full_routing_all_batches and m._full_routing_torch_order for m in methods)
    with pytest.raises(ValueError, match="no fused large-batch switches"):
        gen_levers.construct_gen_levers(SimpleNamespace(layers=[moe(object())]), _dflash_config(), dispatch.NO_PATHS, env)
    with pytest.raises(ValueError, match="no MoE routing method"):
        gen_levers.construct_gen_levers(SimpleNamespace(layers=[]), _dflash_config(), dispatch.NO_PATHS, env)


def test_drafter_conv_fused_replaces_the_module_function_on_dflash7_only(monkeypatch):
    from tensorrt_llm._torch.models import modeling_dflash as md

    original = md.dflash2_grouped_conv
    monkeypatch.setattr(md, "dflash2_grouped_conv", original)
    env = {ENV: "drafter_conv_fused"}
    for config in (SimpleNamespace(spec_config=None), _dflash_config(3)):
        with pytest.raises(ValueError, match="needs DFlash with 7 drafts"):
            gen_levers.construct_gen_levers(object(), config, dispatch.NO_PATHS, env)
    assert md.dflash2_grouped_conv is original
    assert gen_levers.construct_gen_levers(object(), _dflash_config(), dispatch.NO_PATHS, env) == ("drafter_conv_fused",)
    fused = md.dflash2_grouped_conv
    assert fused is not original and fused._d8_original is original
    gen_levers.construct_gen_levers(object(), _dflash_config(), dispatch.NO_PATHS, env)  # idempotent
    assert md.dflash2_grouped_conv._d8_original is original


def test_drafter_topk_fused_installs_the_hook_on_dflash7_only(monkeypatch):
    from tensorrt_llm._torch.speculative import dflash as _dflash

    calls = []
    monkeypatch.setattr(_dflash, "set_draft_topk", lambda fn, source: calls.append((fn, source)))
    env = {ENV: "drafter_topk_fused"}
    for config in (SimpleNamespace(spec_config=None), _dflash_config(3)):
        with pytest.raises(ValueError, match="needs DFlash with 7 drafts"):
            gen_levers.construct_gen_levers(object(), config, dispatch.NO_PATHS, env)
    assert calls == []
    assert gen_levers.construct_gen_levers(object(), _dflash_config(), dispatch.NO_PATHS, env) == ("drafter_topk_fused",)
    assert len(calls) == 1 and "drafter_topk_fused" in calls[0][1]
