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
    monkeypatch.setattr(layers, "install_global_verify_split_kv", lambda model, plan: calls.append((model, plan)))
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
