# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The disaggregated router's prefix-streaming retry (TRTLLM_DISAGG_PREFIX_RETRY): a generation server that answers with
PREFIX_STREAM_RETRY_MARKER (an HTTP error, or the first event of a stream) makes the router run the request once more
through a context server, and the client still gets exactly one response. The retry runs under a fresh id for the
workers (the first attempt may still be live on one of them for a moment), with retry_of = the first attempt's id on
the context and generation requests, no landed prefix asked for and none released. Counted; a failed retry raises."""

import asyncio

import pytest

from tensorrt_llm.disaggregated_params import PREFIX_STREAM_RETRY_MARKER
from tensorrt_llm.serve.openai_client import PrefixStreamRetry
from tensorrt_llm.serve.openai_disagg_service import OpenAIDisaggregatedService
from tensorrt_llm.serve.openai_protocol import (
    CompletionRequest,
    CompletionResponse,
    CompletionResponseChoice,
    DisaggregatedParams,
    UsageInfo,
)

X = 4242  # the first attempt's disaggregated request id
Y = 5000  # the retry's: the coordinator's next id
ERROR_EVENT = (b'data: {"error": {"message": "' + PREFIX_STREAM_RETRY_MARKER.encode() +
               b' landing failed after release", "type": "server_error", "code": null, "param": null}}\n\n')


class Router:
    def __init__(self, name):
        self.name, self.calls = name, []

    async def get_next_server(self, request, exclude_server=None, req_id=None):
        self.calls.append(req_id)
        return f"{self.name}{len(self.calls)}", {}


class Client:
    """Answers the n-th send with ``answers[n]``: a value, an exception to raise, or a list of stream chunks."""

    def __init__(self, answers):
        self.answers, self.sent = list(answers), []

    async def send_request(self, request, server=None, hooks=None, req_id=None):
        self.sent.append((request.model_copy(deep=True), server, req_id))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, list):

            async def stream():
                for chunk in answer:
                    yield chunk

            return stream()
        return answer


class Coordinator:
    def __init__(self):
        self.next = Y

    async def get_disagg_request_id(self):
        self.next += 1
        return self.next - 1


def _ctx_response(k=None, rid=X, released=False):
    params = DisaggregatedParams(request_type="context_only", ctx_request_id=7, disagg_request_id=rid)
    if k is not None:
        params.prefix_stream_blocks = k
    if released:
        params.prefix_stream_released = True
    return CompletionResponse(
        model="m",
        choices=[CompletionResponseChoice(index=0, text="", finish_reason="length", disaggregated_params=params)],
        usage=UsageInfo(prompt_tokens=3, completion_tokens=1, total_tokens=4),
        prompt_token_ids=[1, 2, 3],
    )


def _service(ctx_answers, gen_answers):
    svc = object.__new__(OpenAIDisaggregatedService)
    svc._schedule_style = None
    svc._tokids_ctxbytes = False
    svc._strip_gen_message_history = False
    svc._subagent_affinity_scope = "both"
    svc._ctx_router, svc._gen_router = Router("ctx"), Router("gen")
    svc._ctx_client, svc._gen_client = Client(ctx_answers), Client(gen_answers)
    svc._prefix_retry_on = True
    svc._prefix_retry_stats = {"requests": 0, "k_requests": 0, "retries": 0, "retry_failures": 0}
    svc._prefix_retry_every_s = 1e9
    svc._prefix_retry_last_log = 0.0
    svc._coordinator = Coordinator()
    return svc


def _first_attempt(svc, stream):
    """What _send_disagg_request_ctx_first has at the generation send: the client request, its retry base and the
    generation request built from the first context response (k = 31)."""
    request = CompletionRequest(model="m", prompt="hello", stream=stream)
    base = svc._retry_base(request)
    gen_req = svc._get_gen_request(request, _ctx_response(k=31, released=True), X)
    return base, gen_req


def _run(svc, stream):
    base, gen_req = _first_attempt(svc, stream)

    async def go():
        out = await svc._send_gen_or_retry(gen_req, "gen0", None, X, base, X, _ctx_response(k=31, released=True))
        if stream:
            return [chunk async for chunk in out]
        return out

    return asyncio.run(go())


def _check_retry(svc):
    (ctx_req, _, ctx_rid), = svc._ctx_client.sent
    p = ctx_req.disaggregated_params
    assert (p.request_type, p.disagg_request_id, p.retry_of, p.prefix_stream_blocks) == ("context_only", Y, X, None)
    assert p.prefix_stream_released is None
    assert ctx_req.prompt == "hello" and ctx_rid == Y  # the client's own prompt, the attempt's own id
    retry_gen, _, gen_rid = svc._gen_client.sent[1]
    g = retry_gen.disaggregated_params
    assert (g.request_type, g.disagg_request_id, g.retry_of, gen_rid) == ("generation_only", Y, X, Y)
    assert not g.prefix_stream_released
    assert svc._ctx_router.calls == [Y] and svc._gen_router.calls == [Y]
    st = svc._prefix_retry_stats
    assert (st["requests"], st["k_requests"], st["retries"], st["retry_failures"]) == (1, 1, 1, 0)
    assert "retries through a context (rung 3) 1" in svc._prefix_retry_summary()


def test_http_error_marker_retries_once_through_a_context():
    final = object()
    svc = _service([_ctx_response(rid=Y)],
                   [PrefixStreamRetry(PREFIX_STREAM_RETRY_MARKER + " landing failed"), final])
    assert _run(svc, stream=False) is final
    _check_retry(svc)


def test_stream_marker_event_retries_and_the_client_sees_only_the_retry():
    svc = _service([_ctx_response(rid=Y)], [[ERROR_EVENT], [b"data: a\n\n", b"data: b\n\n"]])
    assert _run(svc, stream=True) == [b"data: a\n\n", b"data: b\n\n"]
    _check_retry(svc)


def test_normal_stream_is_passed_through_whole():
    chunks = [b"data: a\n\n", b"data: b\n\n", b"data: [DONE]\n\n"]
    svc = _service([], [chunks])
    assert _run(svc, stream=True) == chunks
    assert svc._ctx_client.sent == [] and svc._prefix_retry_stats["retries"] == 0


def test_other_errors_are_not_retried():
    svc = _service([], [RuntimeError("boom")])
    with pytest.raises(RuntimeError):
        _run(svc, stream=False)
    assert svc._ctx_client.sent == [] and svc._prefix_retry_stats["retries"] == 0


def test_a_failed_retry_is_counted_and_raised():
    svc = _service([ConnectionError("ctx down")], [PrefixStreamRetry(PREFIX_STREAM_RETRY_MARKER)])
    with pytest.raises(ConnectionError):
        _run(svc, stream=False)
    st = svc._prefix_retry_stats
    assert (st["retries"], st["retry_failures"]) == (1, 1)
    assert "retries failed (rung 4) 1" in svc._prefix_retry_summary()
