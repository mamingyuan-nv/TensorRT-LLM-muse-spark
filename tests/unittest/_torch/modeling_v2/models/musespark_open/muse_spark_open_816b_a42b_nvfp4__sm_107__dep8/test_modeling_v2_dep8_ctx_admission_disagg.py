# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DEP8 context admission on a disaggregated context server (MUSESPARK_OPEN_DEP8_CTX_ADMISSION).

Host-only: the opt-in, its limits, the inactive reason and the hold decision with the
disaggregated context server's limits. No GPU, no model.
"""

import types

import pytest

runtime = pytest.importorskip(
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.runtime")

N = len(runtime.ROW_FIELDS)


def _row(n_ctx=0, tokens=0, n_gen=0, saturated=0, kv=0, waited=0, since=0, pad=0, cont=0):
    row = [0] * N
    row[runtime.N_CTX] = n_ctx
    row[runtime.CTX_TOKENS] = tokens
    row[runtime.N_GEN] = n_gen
    row[runtime.SATURATED] = saturated
    row[runtime.KV_PRESSURE] = kv
    row[runtime.WAITED_MS] = waited
    row[runtime.SINCE_ARRIVAL_MS] = since
    row[runtime.PAD_BLOCKED] = pad
    row[runtime.CONTINUATION] = cont
    return row


def _executor(transceiver):
    return types.SimpleNamespace(enable_attention_dp=True,
                                 dist=types.SimpleNamespace(pp_size=1),
                                 is_encoder_decoder=False,
                                 kv_cache_transceiver=object() if transceiver else None)


@pytest.mark.parametrize("env, expected", [
    ({}, None),
    ({"MUSESPARK_OPEN_DEP8_CTX_ADMISSION": "1"}, None),  # no role: off
    ({"MUSESPARK_OPEN_DEP8_CTX_ADMISSION": "1", "MUSESPARK_OPEN_DEP8_SERVER_ROLE": "gen"}, None),
    ({"MUSESPARK_OPEN_DEP8_CTX_ADMISSION": "0", "MUSESPARK_OPEN_DEP8_SERVER_ROLE": "ctx"}, None),
    ({"MUSESPARK_OPEN_DEP8_CTX_ADMISSION": "1", "MUSESPARK_OPEN_DEP8_SERVER_ROLE": "ctx"},
     "default"),
])
def test_opt_in_needs_the_switch_and_the_ctx_role(env, expected):
    limits = runtime.disagg_ctx_limits(env)
    if expected is None:
        assert limits is None
    else:
        assert limits == runtime.DISAGG_CTX_ADMISSION


def test_limit_overrides():
    env = {"MUSESPARK_OPEN_DEP8_CTX_ADMISSION": "1", "MUSESPARK_OPEN_DEP8_SERVER_ROLE": "ctx",
           "MUSESPARK_OPEN_DEP8_CTX_ADMISSION_LIMITS": "max_wait_ms=450, min_tokens=4000,empty_rank_ms=off"}
    limits = runtime.disagg_ctx_limits(env)
    assert limits.max_wait_ms == 450.0 and limits.min_tokens == 4000 and limits.empty_rank_ms is None
    assert limits.stall_ms == runtime.DISAGG_CTX_ADMISSION.stall_ms
    with pytest.raises(ValueError):
        runtime.disagg_ctx_limits({**env, "MUSESPARK_OPEN_DEP8_CTX_ADMISSION_LIMITS": "nope=1"})


def test_inactive_reason(monkeypatch):
    for k in ("MUSESPARK_OPEN_DEP8_CTX_ADMISSION", "MUSESPARK_OPEN_DEP8_SERVER_ROLE",
              "MUSESPARK_OPEN_DEP8_CTX_ADMISSION_LIMITS"):
        monkeypatch.delenv(k, raising=False)
    assert runtime.inactive_reason(_executor(transceiver=False)) is None  # aggregated: unchanged
    assert "disaggregated serving" in runtime.inactive_reason(_executor(transceiver=True))
    monkeypatch.setenv("MUSESPARK_OPEN_DEP8_CTX_ADMISSION", "1")
    monkeypatch.setenv("MUSESPARK_OPEN_DEP8_SERVER_ROLE", "gen")
    assert runtime.inactive_reason(_executor(transceiver=True)) is not None  # a generation server: never
    monkeypatch.setenv("MUSESPARK_OPEN_DEP8_SERVER_ROLE", "ctx")
    assert runtime.inactive_reason(_executor(transceiver=True)) is None


def test_decide_with_the_context_server_limits():
    lim = runtime.DISAGG_CTX_ADMISSION
    # one rank with a first chunk, three empty: hold within the limits
    rows = [_row(n_ctx=1, tokens=3000, waited=100, since=50)] + [_row() for _ in range(3)]
    assert runtime.decide(rows, lim, wait_iters=10) == (True, "hold")
    # the wall-clock limit releases
    rows[0] = _row(n_ctx=1, tokens=3000, waited=int(lim.max_wait_ms), since=10)
    assert runtime.decide(rows, lim, wait_iters=10)[1] == "max_ms"
    # no arrival for the stall time releases
    rows[0] = _row(n_ctx=1, tokens=3000, waited=100, since=int(lim.stall_ms))
    assert runtime.decide(rows, lim, wait_iters=10)[1] == "stall"
    # a continuing prefill anywhere: never hold
    rows = [_row(n_ctx=1, tokens=3000), _row(n_ctx=1, tokens=8000, cont=1), _row(), _row()]
    assert runtime.decide(rows, lim, wait_iters=0) == (False, "continuation")
    # every rank full or saturated: release
    rows = [_row(n_ctx=2, tokens=6500), _row(n_ctx=1, tokens=2000, saturated=1), _row(n_ctx=3, tokens=7000),
            _row(n_ctx=2, tokens=6000)]
    assert runtime.decide(rows, lim, wait_iters=0) == (False, "full")
