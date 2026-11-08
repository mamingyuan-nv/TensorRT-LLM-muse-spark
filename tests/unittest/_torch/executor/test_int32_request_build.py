# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Engine edit E4: the int32 LlmRequest build (TLLM_INT32_REQUEST_BUILD; port of GLM-5.3 845537877a).

Needs the E4 bindings (``Request.input_token_ids_array``); without them every test here skips (the E4 gate mounts them
and requires 0 skipped). On D2x-size prompts (27k / 122k / 250k / 714k tokens), context-only and generation-only with
context-phase params: the array is int32 and equal to ``input_token_ids``, and the LlmRequest built from it is
field-equal to the list build. The startup probe passes. ``LlmRequest`` still accepts a list, a tuple and refuses
garbage as before. A lab timing of the two builds is printed (DIAGNOSTIC).
"""

import random
import time

import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import executor_request_to_llm_request, probe_fast_input_tokens
from tensorrt_llm.bindings import executor as trtllm

pytestmark = pytest.mark.cpu_only
if not hasattr(trtllm.Request, "input_token_ids_array"):
    pytest.skip("the bindings lack Request.input_token_ids_array (engine edit E4 not mounted)", allow_module_level=True)

SIZES = [27_000, 122_000, 250_000, 714_000]


def _request(n, gen_only, seed):
    rng = random.Random(seed)
    tokens = [rng.randint(0, 202_047) for _ in range(n)]
    kwargs = dict(input_token_ids=tokens, max_tokens=rng.randint(1, 4096), end_id=7, client_id=seed)
    if gen_only:
        kwargs["type"] = trtllm.RequestType.REQUEST_TYPE_GENERATION_ONLY
        kwargs["context_phase_params"] = trtllm.ContextPhaseParams([rng.randint(0, 9)], seed, None, [1, 2, 3], None, None)
    return trtllm.Request(**kwargs), tokens


def _fields(r):
    out = {}
    for name in ("request_id", "py_request_id", "max_new_tokens", "prompt_len", "py_prompt_len", "py_orig_prompt_len",
                 "is_context_only_request", "is_generation_only_request", "py_end_id", "client_id", "priority",
                 "py_draft_tokens", "py_max_new_tokens"):
        value = getattr(r, name, "<missing>")
        # Bound getters (LlmRequest.priority) compare by identity; compare their values.
        out[name] = value() if callable(value) else value
    out["tokens"] = r.get_tokens(0)
    out["llm_request_type"] = str(r.llm_request_type)
    cpp = getattr(r, "context_phase_params", None)
    out["ctx_phase"] = None if cpp is None else (list(cpp.first_gen_tokens), cpp.req_id, cpp.draft_tokens)
    sc = r.sampling_config
    out["sampling"] = (sc.beam_width, sc.num_return_sequences)
    out["children"] = [c.request_id for c in r.child_requests]
    return out


@pytest.mark.parametrize("gen_only", [False, True])
@pytest.mark.parametrize("n", SIZES)
def test_array_build_is_field_equal_to_the_list_build(n, gen_only):
    request, tokens = _request(n, gen_only, seed=n + gen_only)
    arr = request.input_token_ids_array
    assert str(arr.dtype) == "int32" and arr.shape == (n,) and not arr.flags.writeable
    assert arr.tolist() == tokens == request.input_token_ids
    t0 = time.perf_counter()
    ref = executor_request_to_llm_request(42, request, [], False)
    t1 = time.perf_counter()
    fast = executor_request_to_llm_request(42, request, [], False, fast_input_tokens=True)
    t2 = time.perf_counter()
    assert _fields(fast) == _fields(ref)
    print(f"E4_TIMING n={n} gen_only={gen_only}: list build {1e3 * (t1 - t0):.2f} ms, array build {1e3 * (t2 - t1):.2f} ms")


def test_the_array_outlives_its_request():
    request, tokens = _request(4096, False, seed=1)
    arr = request.input_token_ids_array
    del request
    assert arr.tolist() == tokens


def test_the_startup_probe_passes():
    assert probe_fast_input_tokens() is None


def test_other_sequences_still_build():
    request, tokens = _request(64, False, seed=2)
    for given in (tokens, tuple(tokens)):
        r = executor_request_to_llm_request(1, request, [], False, input_token_ids=given)
        assert r.get_tokens(0) == tokens
    with pytest.raises((TypeError, RuntimeError)):
        executor_request_to_llm_request(1, request, [], False, input_token_ids=["x"] * 4)
