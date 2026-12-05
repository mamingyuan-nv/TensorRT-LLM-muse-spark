# Copyright (c) 2025-2026, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import os
import time
from typing import Callable, Optional

from tensorrt_llm.disaggregated_params import PREFIX_STREAM_RETRY_MARKER
from tensorrt_llm.llmapi.disagg_utils import ConditionalDisaggConfig, DisaggServerConfig, ServerRole
from tensorrt_llm.logger import logger
from tensorrt_llm.serve.anthropic_protocol import (
    AnthropicCountTokensRequest,
    AnthropicCountTokensResponse,
)
from tensorrt_llm.serve.disagg_coordinator import DisaggCoordinator
from tensorrt_llm.serve.openai_client import OpenAIClient, PrefixStreamRetry
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionRequest,
    CompletionRequest,
    DisaggregatedParams,
    DisaggScheduleStyle,
    UCompletionRequest,
    UCompletionResponse,
)
from tensorrt_llm.serve.openai_service import OpenAIService
from tensorrt_llm.serve.responses_utils import (
    ResponseHooks,
    UCompletionResponseOrGenerator,
    done_generator,
)
from tensorrt_llm.serve.router import CoordinatorDelegatingRouter, KvCacheAwareRouter, Router

# Finish reasons for which a GEN handoff is still pending; any other reason means
# the CTX request already completed and the disagg KV-cache handoff was never set up.
_GEN_PENDING_FINISH_REASONS = ("length", "not_finished")


class OpenAIDisaggregatedService(OpenAIService):
    def __init__(
        self,
        config: DisaggServerConfig,
        coordinator: "DisaggCoordinator",
        client_factory: Callable[[Router, ServerRole], OpenAIClient],
        req_timeout_secs: int = 180,
    ):
        self._config = config
        # The service drives the coordinator's ctx/gen routers uniformly, so serving
        # is identical whether the router is the real one (single-process) or a
        # delegating one that forwards placement to a remote coordinator (worker).
        self._coordinator = coordinator
        self._ctx_router = coordinator.ctx_router
        self._gen_router = coordinator.gen_router
        self._client_factory = client_factory
        self._req_timeout_secs = req_timeout_secs
        # Opt-in body-shrink for generation_only requests; see _get_gen_request.
        self._strip_gen_message_history = config.gen_strip_message_history
        # Opt-in: ask context workers to return prompt_token_ids as base64 int32.
        self._tokids_ctxbytes = config.gen_tokids_ctxbytes
        self._subagent_affinity_scope = config.subagent_affinity_scope

        self._ctx_client = None
        self._gen_client = None
        self._schedule_style = DisaggScheduleStyle.CONTEXT_FIRST
        # Token counting is stateless and cheap, so it is spread over the
        # context workers round-robin rather than going through the router,
        # which would charge the pick against KV-cache-aware load accounting.
        self._count_tokens_rr_counter = 0
        # TRTLLM_DISAGG_GEN_HINT=1 (off by default): at context dispatch, pick the generation server the request is
        # expected to go to (least loaded counting outstanding hints, no reservation), tell the context worker in its
        # request, and prefer it when the generation request is routed if it is still within
        # TRTLLM_DISAGG_GEN_HINT_SLACK of the least loaded server.
        self._gen_hint_on = os.environ.get("TRTLLM_DISAGG_GEN_HINT", "0") == "1"
        self._gen_hint_slack = int(os.environ.get("TRTLLM_DISAGG_GEN_HINT_SLACK", "1"))
        # TRTLLM_DISAGG_GEN_RANK_HINT=<N> (off by default; with TRTLLM_DISAGG_GEN_HINT=1, for generation servers of N
        # attention-DP ranks): with the server hint, name the rank of that server with the fewest outstanding rank
        # hints (gen_rank_hint on the context and generation requests). The generation server takes it within its own
        # slack (TLLM_ADP_GEN_RANK_HINT=1) and counts it honored or broken; a hint for a server the request did not go
        # to is dropped from the generation request.
        self._gen_rank_hint_ranks = int(os.environ.get("TRTLLM_DISAGG_GEN_RANK_HINT", "0") or "0")
        # TRTLLM_DISAGG_PREFIX_RETRY=1 (off by default; prefix streaming's release at prefill end needs it): when the
        # generation server could not land a request's prefix after the context released it
        # (PREFIX_STREAM_RETRY_MARKER, before any token), run the request once more through a context server with
        # the whole prompt in the hand-off, under the same disaggregated request id and with retry_of set. It stays
        # one client request: its TTFT includes the retry. Counted and logged every TRTLLM_PREFIX_STREAM_STATS_S
        # seconds and at teardown.
        self._prefix_retry_on = os.environ.get("TRTLLM_DISAGG_PREFIX_RETRY", "0") == "1"
        self._prefix_retry_stats = {"requests": 0, "k_requests": 0, "retries": 0, "retry_failures": 0}
        self._prefix_retry_every_s = float(os.environ.get("TRTLLM_PREFIX_STREAM_STATS_S", "30"))
        self._prefix_retry_last_log = time.monotonic()

        match self._config.schedule_style:
            case "generation_first":
                self._send_disagg_request = self._send_disagg_request_gen_first
                self._schedule_style = DisaggScheduleStyle.GENERATION_FIRST
                logger.info(
                    f"Using generation first disagg schedule style, schedule_style: {self._config.schedule_style}"
                )
            case _:
                self._send_disagg_request = self._send_disagg_request_ctx_first
                self._schedule_style = DisaggScheduleStyle.CONTEXT_FIRST
                logger.info(
                    f"Using context first disagg schedule style, schedule_style: {self._config.schedule_style}"
                )

    async def openai_completion(
        self, request: UCompletionRequest, hooks: Optional[ResponseHooks] = None
    ) -> UCompletionResponseOrGenerator:
        if not await self.is_ready():
            raise RuntimeError("Cluster is not ready")
        if not isinstance(request.prompt, str):
            # Reject empty prompt lists explicitly so the router does not
            # index prompt[0] on an empty list.
            if isinstance(request.prompt, list) and len(request.prompt) == 0:
                raise ValueError("Disaggregated server does not support empty prompt list")
            # Check if it's a list and contains integers
            if type(request.prompt) is list and len(request.prompt) == 1:
                request.prompt = request.prompt[0]
            elif not isinstance(request.prompt, list) or not all(
                isinstance(x, int) for x in request.prompt
            ):
                raise ValueError(
                    "Disaggregated server currently only supports single string prompt or list of integers in request"
                )

        return await self._send_disagg_request(request, hooks)

    async def openai_chat_completion(
        self, request: UCompletionRequest, hooks: Optional[ResponseHooks] = None
    ) -> UCompletionResponseOrGenerator:
        if not await self.is_ready():
            raise RuntimeError("Cluster is not ready")
        return await self._send_disagg_request(request, hooks)

    async def anthropic_count_tokens(
        self, request: AnthropicCountTokensRequest
    ) -> AnthropicCountTokensResponse:
        """Forward count-tokens to a context worker with the real tokenizer.

        The disaggregated server holds no tokenizer of its own, so counting has
        to happen on a worker. Context workers are the ones that tokenize
        prompts, so the count they return is the one that will actually be used.
        """
        if not await self.is_ready():
            raise RuntimeError("Cluster is not ready")
        servers = self._ctx_router.servers
        if not servers:
            raise RuntimeError("No context servers are available")
        server = servers[self._count_tokens_rr_counter % len(servers)]
        self._count_tokens_rr_counter += 1
        return await self._ctx_client.post_json(
            "v1/messages/count_tokens",
            request,
            AnthropicCountTokensResponse,
            server,
        )

    async def _send_disagg_request_ctx_first(
        self, request: UCompletionRequest, hooks: Optional[ResponseHooks] = None
    ) -> UCompletionResponseOrGenerator:
        # ctx_response contains a http response with ContextPhaseParams attached after prefill compute is done

        if hooks:
            hooks.on_req_begin(request)
        # empty server means client decides which server to use
        ctx_server = None
        disagg_request_id = await self._coordinator.get_disagg_request_id()
        if hooks:
            hooks.on_disagg_request_id(disagg_request_id)
        # reserve a gen_server if conditional disagg is needed
        gen_server, need_ctx = await self._check_conditional_disagg(request, disagg_request_id)
        # Context retries may replace disagg_request_id for the KV-transfer
        # handshake. Keep the ID used to reserve the generation server separate
        # so its coordinator-side load is released under the original key.
        gen_reservation_id = disagg_request_id if gen_server else None
        benchmark_gen_only = await self._check_gen_only_disagg(request)
        need_ctx = need_ctx and not benchmark_gen_only
        ctx_response = None
        gen_req = request
        gen_hint = None
        # (a copy the generation request's in-place edits do not reach, for a prefix-streaming retry)
        retry_base = self._retry_base(request) if self._prefix_retry_on else None
        gen_rank_hint = None
        if need_ctx and not gen_server and self._gen_hint_on and hasattr(self._gen_router, "hint_server"):
            gen_hint = await self._gen_router.hint_server()
            if gen_hint is not None and self._gen_rank_hint_ranks > 0 and hasattr(self._gen_router, "hint_rank"):
                gen_rank_hint = await self._gen_router.hint_rank(gen_hint, self._gen_rank_hint_ranks)
        if need_ctx:
            try:
                # Mark ctx-dispatch start: arrival->here is the pre-ctx wait in the
                # orchestrator/fleet (accept queue + event loop + pipeline).
                if hooks:
                    hooks.on_ctx_dispatch(request)
                ctx_req = self._get_ctx_request(request, disagg_request_id)
                if gen_hint is not None and ctx_req.disaggregated_params is not None:
                    ctx_req.disaggregated_params.gen_server_hint = gen_hint
                    # and its id as its ranks name it (instance_name), when it reports one
                    name_of = getattr(self._gen_router, "server_instance_name", None)
                    server_id = name_of(gen_hint) if name_of is not None else None
                    if server_id:
                        ctx_req.disaggregated_params.gen_server_id = server_id
                    if gen_rank_hint is not None:
                        ctx_req.disaggregated_params.gen_rank_hint = gen_rank_hint
                routed_id = disagg_request_id
                # ctx generator is empty
                ctx_server, ctx_info = await self._ctx_router.get_next_server(
                    ctx_req, exclude_server=gen_server, req_id=disagg_request_id
                )
                self._attach_kv_l1_hint(ctx_req, ctx_info)
                ctx_response = await self._ctx_client.send_request(
                    ctx_req, server=ctx_server, hooks=hooks, req_id=disagg_request_id
                )
                await self._verify_ctx_response(ctx_response)
                ctx_response_disagg_params = ctx_response.choices[0].disaggregated_params
                await self._note_kv_l1_placement(routed_id, ctx_server, ctx_response_disagg_params)
                if ctx_response_disagg_params.disagg_request_id is not None:
                    disagg_request_id = ctx_response_disagg_params.disagg_request_id
                    if hooks:
                        hooks.on_disagg_request_id(disagg_request_id)
                gen_req = self._get_gen_request(request, ctx_response, disagg_request_id)
            except Exception:
                if gen_server:
                    await self._gen_router.finish_request(
                        request, success=False, req_id=gen_reservation_id
                    )
                if gen_hint is not None:
                    await self._gen_router.drop_hint(gen_hint)
                if gen_rank_hint is not None:
                    await self._gen_router.drop_rank_hint(gen_hint, gen_rank_hint)
                raise
        else:
            # When need_ctx=False the gen server handles full generation and
            # must not see client-supplied disaggregated handoff params. The
            # benchmark-only path above is the only trusted source here.
            if not benchmark_gen_only:
                gen_req = request.model_copy(update={"disaggregated_params": None})
        self._strip_gen_subagent_affinity(gen_req)
        if ctx_response is None or self._need_gen(ctx_response):
            if not gen_server:
                if gen_hint is not None:
                    gen_server, _ = await self._gen_router.get_hinted_server(
                        gen_req, gen_hint, self._gen_hint_slack,
                        exclude_server=ctx_server, req_id=disagg_request_id
                    )
                    if gen_rank_hint is not None:
                        await self._gen_router.drop_rank_hint(gen_hint, gen_rank_hint)
                        if gen_server != gen_hint and gen_req.disaggregated_params is not None:
                            gen_req.disaggregated_params.gen_rank_hint = None  # a rank of another server
                else:
                    gen_server, _ = await self._gen_router.get_next_server(
                        gen_req, exclude_server=ctx_server, req_id=disagg_request_id
                    )
                gen_reservation_id = disagg_request_id
            if retry_base is not None and ctx_response is not None:
                return await self._send_gen_or_retry(
                    gen_req, gen_server, hooks, gen_reservation_id, retry_base, disagg_request_id, ctx_response
                )
            gen_response = await self._gen_client.send_request(
                gen_req, server=gen_server, hooks=hooks, req_id=gen_reservation_id
            )
            return gen_response
        else:
            if gen_server:
                await self._gen_router.finish_request(request, req_id=gen_reservation_id)
            if gen_hint is not None:
                await self._gen_router.drop_hint(gen_hint)
            if gen_rank_hint is not None:
                await self._gen_router.drop_rank_hint(gen_hint, gen_rank_hint)
            if hooks:
                hooks.on_resp_done("", request, ctx_response)
            if request.stream:
                # ctx client will never return a generator when streaming is requested
                # make up for this by returning a done generator
                return done_generator()
            return ctx_response

    # -- prefix streaming: the router's retry through a context with the whole prompt (TRTLLM_DISAGG_PREFIX_RETRY) --

    @staticmethod
    def _retry_base(request: UCompletionRequest) -> UCompletionRequest:
        """A copy of the client request out of reach of the generation request's in-place edits.

        (_get_gen_request rewrites the prompt, messages and disaggregated params; the subagent affinity is cleared.)
        """
        update = {}
        if request.conversation_params is not None:
            update["conversation_params"] = request.conversation_params.model_copy()
        return request.model_copy(update=update)

    async def _send_gen_or_retry(
        self, gen_req, gen_server, hooks, gen_reservation_id, retry_base, disagg_request_id, ctx_response
    ) -> UCompletionResponseOrGenerator:
        """Send the generation request, or run the request again through a context server.

        The second happens when the generation server answers with PREFIX_STREAM_RETRY_MARKER: an HTTP error, or the
        first event of a stream.
        """
        stats = self._prefix_retry_stats
        stats["requests"] += 1
        if getattr(ctx_response.choices[0].disaggregated_params, "prefix_stream_blocks", None):
            stats["k_requests"] += 1
        self._prefix_retry_log()
        try:
            gen_response = await self._gen_client.send_request(
                gen_req, server=gen_server, hooks=hooks, req_id=gen_reservation_id
            )
        except PrefixStreamRetry as e:
            return await self._prefix_retry(retry_base, disagg_request_id, hooks, str(e))
        if not gen_req.stream:
            return gen_response
        peeked = await self._peek_stream(gen_response)
        if peeked is None:
            return await self._prefix_retry(retry_base, disagg_request_id, hooks, "stream")
        return peeked

    @staticmethod
    async def _peek_stream(gen_response):
        """The stream with its first chunk put back, or None when that chunk is the retry marker's error event.

        On the marker the stream is closed. The client gets nothing before the first token anyway, so TTFT does not
        change.
        """
        try:
            first = await gen_response.__anext__()
        except StopAsyncIteration:
            first = None
        text = first.decode(errors="ignore") if isinstance(first, (bytes, bytearray)) else str(first or "")
        if PREFIX_STREAM_RETRY_MARKER in text and '"error"' in text:
            await gen_response.aclose()
            return None

        async def chained():
            try:
                if first is not None:
                    yield first
                async for chunk in gen_response:
                    yield chunk
            finally:
                await gen_response.aclose()

        return chained()

    async def _prefix_retry(self, base, disagg_request_id, hooks, why: str) -> UCompletionResponseOrGenerator:
        """Run ``base`` again through a context server with the whole prompt in the hand-off, at most once.

        The second attempt gets a fresh disaggregated request id for the workers (the first attempt's may still be
        live on a context or generation worker for a moment: the attempt's own id keeps the two apart) and carries
        ``retry_of`` = the first attempt's id on the context and generation requests, by which an external KV pool
        knows it as the same request. No generation hint.
        """
        stats = self._prefix_retry_stats
        stats["retries"] += 1
        try:
            attempt_id = await self._coordinator.get_disagg_request_id()
            logger.warning(
                f"prefix streaming: request {disagg_request_id} retried through a context server as {attempt_id} "
                f"({why})"
            )
            if hooks:
                hooks.on_disagg_request_id(attempt_id)
            request = self._retry_base(base)
            ctx_req = self._get_ctx_request(request, attempt_id)
            ctx_req.disaggregated_params.retry_of = disagg_request_id
            ctx_server, ctx_info = await self._ctx_router.get_next_server(ctx_req, req_id=attempt_id)
            self._attach_kv_l1_hint(ctx_req, ctx_info)
            ctx_response = await self._ctx_client.send_request(
                ctx_req, server=ctx_server, hooks=hooks, req_id=attempt_id
            )
            await self._verify_ctx_response(ctx_response)
            if not self._need_gen(ctx_response):
                if hooks:
                    hooks.on_resp_done("", request, ctx_response)
                return done_generator() if request.stream else ctx_response
            # (the context client's own HTTP retry may have re-issued the id for the KV-transfer handshake)
            rid = ctx_response.choices[0].disaggregated_params.disagg_request_id
            rid = attempt_id if rid is None else rid
            gen_req = self._get_gen_request(request, ctx_response, rid)
            gen_req.disaggregated_params.retry_of = disagg_request_id
            self._strip_gen_subagent_affinity(gen_req)
            gen_server, _ = await self._gen_router.get_next_server(gen_req, exclude_server=ctx_server, req_id=rid)
            return await self._gen_client.send_request(gen_req, server=gen_server, hooks=hooks, req_id=rid)
        except Exception:
            stats["retry_failures"] += 1
            raise
        finally:
            self._prefix_retry_log()

    def _prefix_retry_summary(self) -> str:
        st = self._prefix_retry_stats
        share = 100.0 * st["retries"] / st["k_requests"] if st["k_requests"] else 0.0
        return (f"prefix_stream router: generation requests {st['requests']}, with a landed prefix (k>0) "
                f"{st['k_requests']}, retries through a context (rung 3) {st['retries']} ({share:.3f} % of k>0), "
                f"retries failed (rung 4) {st['retry_failures']}")

    def _prefix_retry_log(self) -> None:
        now = time.monotonic()
        if now - self._prefix_retry_last_log >= self._prefix_retry_every_s:
            self._prefix_retry_last_log = now
            logger.info(self._prefix_retry_summary())

    @staticmethod
    def _attach_kv_l1_hint(ctx_req: UCompletionRequest, ctx_info) -> None:
        """Put the context router's cross-worker donor hint on the context request (TRTLLM_KV_L1_GLOBAL)."""
        hint = ctx_info.get("kv_l1_hint") if isinstance(ctx_info, dict) else None
        if hint is not None and ctx_req.disaggregated_params is not None:
            ctx_req.disaggregated_params.kv_l1_hint = hint

    async def _note_kv_l1_placement(self, routed_id, ctx_server, ctx_disagg_params) -> None:
        """Tell the context router which attention-DP rank served the prompt (feeds its cross-worker index)."""
        try:
            await self._ctx_router.note_ctx_placement(
                routed_id, ctx_server, getattr(ctx_disagg_params, "ctx_dp_rank", None)
            )
        except Exception as e:  # noqa: BLE001 - the index misses one placement, the request goes on
            logger.warning(f"Recording the context placement for the KV L1 index failed: {e}")

    def _need_gen(self, response: UCompletionResponse) -> bool:
        if response and response.choices[0].finish_reason not in _GEN_PENDING_FINISH_REASONS:
            del response.choices[0].disaggregated_params
            return False
        return True

    def _get_ctx_request(
        self, request: UCompletionRequest, disagg_request_id: Optional[int]
    ) -> UCompletionRequest:
        update = {
            "disaggregated_params": DisaggregatedParams(
                request_type="context_only",
                disagg_request_id=disagg_request_id,
                schedule_style=self._schedule_style,
                return_prompt_token_ids_b64=self._tokids_ctxbytes,
            ),
            "stream": False,
            "stream_options": None,
        }
        # Isolate context affinity from the generation request's shallow copy.
        if request.conversation_params is not None:
            update["conversation_params"] = request.conversation_params.model_copy()
        ctx_request = request.model_copy(update=update)
        return ctx_request

    def _strip_gen_subagent_affinity(self, gen_req: UCompletionRequest) -> None:
        """Keep generation parent affinity only for the "both" scope."""
        if self._subagent_affinity_scope == "both":
            return
        if gen_req.conversation_params is not None:
            gen_req.conversation_params.subagent_affinity_id = None

    def _get_gen_request(
        self,
        request: UCompletionRequest,
        ctx_response: Optional[UCompletionResponse],
        disagg_request_id: Optional[int],
        ctx_server_info: Optional[dict] = None,
    ) -> UCompletionRequest:
        if ctx_response:
            request.disaggregated_params = ctx_response.choices[0].disaggregated_params
            request.disaggregated_params.request_type = "generation_only"
            request.disaggregated_params.schedule_style = self._schedule_style
            request.disaggregated_params.ctx_usage = ctx_response.usage
            # Replace the string prompt with prompt_tokens_ids
            if isinstance(request, CompletionRequest):
                request.prompt = ctx_response.prompt_token_ids
            elif isinstance(request, ChatCompletionRequest):
                # Relay the base64 token-id string verbatim (no int-list
                # materialization on the orchestrator loop), else the int array.
                if ctx_response.prompt_token_ids_b64 is not None:
                    request.prompt_token_ids_b64 = ctx_response.prompt_token_ids_b64
                else:
                    request.prompt_token_ids = ctx_response.prompt_token_ids
                # Opt-in: drop conversation history so the gen worker doesn't
                # re-parse the full conversation JSON (dominates its GIL at high
                # concurrency). It uses prompt_token_ids and only reads the last
                # message; tools are preserved. Config-gated because it's unsafe
                # for harmony/multimodal workers (model type is fixed per deploy).
                if (
                    self._strip_gen_message_history
                    and request.messages
                    and len(request.messages) > 1
                ):
                    request.messages = request.messages[-1:]
        else:
            # no ctx response, it's either a generation-only request or a generation-first disagg request
            request.disaggregated_params = DisaggregatedParams(
                request_type="generation_only",
                ctx_request_id=disagg_request_id,
                disagg_request_id=disagg_request_id,
                schedule_style=self._schedule_style,
            )
        if ctx_server_info and "server_info" in ctx_server_info:
            disaggregated_params = ctx_server_info["server_info"].get("disaggregated_params", {})
            if disaggregated_params:
                # ctx_info_endpoint from get_disaggregated_params() is a list;
                # the Pydantic model expects a single str.
                ep = disaggregated_params.get("ctx_info_endpoint")
                if isinstance(ep, list) and ep:
                    disaggregated_params = {**disaggregated_params, "ctx_info_endpoint": ep[0]}
                request.disaggregated_params = request.disaggregated_params.model_copy(
                    update=disaggregated_params
                )

        request.disaggregated_params.disagg_request_id = disagg_request_id
        return request

    async def _check_conditional_disagg(self, request: UCompletionRequest, req_id: int) -> bool:
        if self.conditional_disagg_config:
            local_gen_router = (
                self._gen_router._local
                if isinstance(self._gen_router, CoordinatorDelegatingRouter)
                else self._gen_router
            )
            if not isinstance(local_gen_router, KvCacheAwareRouter):
                raise TypeError(
                    "conditional disaggregation requires a KV-cache-aware generation router"
                )
            # Query kv cache status and select a best gen_server.
            # The server is reserved for generation request
            gen_server, info = await self._gen_router.get_next_server(request, req_id=req_id)
            match_length = info["match_length"]
            total_length = info["num_tokens"]
            need_ctx_decision = (
                match_length == 0
                or total_length - match_length
                > self.conditional_disagg_config.max_local_prefill_length
            )
            # Visibility hook for verifying bypass triggers in disagg deployments.
            logger.debug(
                f"[conditional_disagg] gen={gen_server} match={match_length} "
                f"total={total_length} residual={total_length - match_length} "
                f"max_local_prefill_length="
                f"{self.conditional_disagg_config.max_local_prefill_length} "
                f"→ need_ctx={need_ctx_decision}"
            )
            return gen_server, need_ctx_decision
        return None, True

    async def _check_gen_only_disagg(self, request: UCompletionRequest) -> bool:
        if os.getenv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY") == "1":
            # Hard-code first token, ctx_request_id for testing
            request.disaggregated_params = DisaggregatedParams(
                request_type="generation_only",
                first_gen_tokens=[7],
                ctx_request_id=1,
                encoded_opaque_state=None,
                draft_tokens=None,
            )
            request.ignore_eos = True
            return True
        return False

    async def is_ready(self) -> bool:
        # Per-request readiness gate for the /v1/ handlers (the server's /health
        # and /cluster_info hook the coordinator directly). Cluster topology
        # (cluster_info) is the coordinator's concern, not the request service's.
        return await self._coordinator.is_ready()

    @property
    def conditional_disagg_config(self) -> Optional[ConditionalDisaggConfig]:
        return self._config.conditional_disagg_config

    async def setup(self) -> None:
        # Build the request-sending clients from the coordinator's routers and share
        # them with the coordinator service so its readiness checks use the same pool.
        self._ctx_client = self._client_factory(
            self._ctx_router, ServerRole.CONTEXT, self._config.max_retries
        )
        self._gen_client = self._client_factory(
            self._gen_router, ServerRole.GENERATION, self._config.max_retries
        )
        if hasattr(self._coordinator, "set_clients"):
            self._coordinator.set_clients(self._ctx_client, self._gen_client)
        await self._coordinator.start()

    async def teardown(self) -> None:
        if self._prefix_retry_on:
            logger.info(f"{self._prefix_retry_summary()} (final)")
        await self._ctx_client.shutdown()
        await self._gen_client.shutdown()
        await self._coordinator.stop()

    async def _verify_ctx_response(self, ctx_response: UCompletionResponse) -> None:
        if ctx_response:
            for idx, choice in enumerate(ctx_response.choices):
                if choice.disaggregated_params is None:
                    raise ValueError(
                        f"Context server choice {idx} did not return disaggregated params."
                        f" finish_reason={choice.finish_reason!r}"
                    )
                # A CTX request that finished early (e.g. EOS during prefill) never
                # sets up the KV-cache handoff, so ctx_request_id/disagg_request_id
                # stay None. Only enforce them when a GEN handoff is still pending --
                # mirroring _need_gen, which skips the handoff for these responses.
                if choice.finish_reason in _GEN_PENDING_FINISH_REASONS:
                    if choice.disaggregated_params.ctx_request_id is None:
                        raise ValueError(
                            f"Invalid disaggregated params: ctx_request_id is None for choice {idx}."
                            f" finish_reason={choice.finish_reason!r},"
                            f" disagg_request_id={choice.disaggregated_params.disagg_request_id!r}"
                        )
                    if choice.disaggregated_params.disagg_request_id is None:
                        raise ValueError(
                            f"Invalid disaggregated params: disagg_request_id is None for choice {idx}."
                            f" finish_reason={choice.finish_reason!r},"
                            f" ctx_request_id={choice.disaggregated_params.ctx_request_id!r}"
                        )
            return ctx_response

    async def _send_disagg_request_gen_first(
        self, request: UCompletionRequest, hooks: Optional[ResponseHooks] = None
    ) -> UCompletionResponse:
        if hooks:
            hooks.on_req_begin(request)
        # empty server means client decides which server to use
        need_ctx = not (await self._check_gen_only_disagg(request))
        ctx_server, gen_server = None, None
        ctx_server_info = None
        ctx_req, gen_req = None, None
        # Single-issuer disagg id (see _send_disagg_request_ctx_first): fetch from
        # the coordinator so fleet workers never mint colliding ids.
        disagg_request_id = await self._coordinator.get_disagg_request_id()
        if hooks:
            hooks.on_disagg_request_id(disagg_request_id)
        if need_ctx:
            # arrival->here = pre-ctx wait in the orchestrator/fleet.
            if hooks:
                hooks.on_ctx_dispatch(request)
            ctx_server, ctx_server_info = await self._ctx_router.get_next_server(
                request, req_id=disagg_request_id
            )
            ctx_req = self._get_ctx_request(request, disagg_request_id)
        gen_req = self._get_gen_request(
            request,
            ctx_response=None,
            disagg_request_id=disagg_request_id,
            ctx_server_info=ctx_server_info,
        )
        self._strip_gen_subagent_affinity(gen_req)

        if request.stream and need_ctx:
            # For streaming gen_first requests, the gen client returns a lazy
            # async generator whose HTTP POST only fires when iterated. The ctx
            # server blocks waiting for the gen server's rx session (gen_first
            # protocol). Using asyncio.gather would deadlock: ctx waits for gen
            # server, but gen POST is deferred until the generator is consumed,
            # and the generator isn't consumed until gather returns.
            #
            # Fix: eagerly start consuming the gen generator in a background
            # task so the HTTP POST fires, then pipe chunks through a queue.
            gen_response = await self._gen_client.send_request(
                gen_req, server=gen_server, hooks=hooks, req_id=disagg_request_id
            )

            queue: asyncio.Queue = asyncio.Queue()

            async def _consume_gen():
                try:
                    async for chunk in gen_response:
                        await queue.put(chunk)
                except Exception as e:
                    await queue.put(e)
                await queue.put(None)  # sentinel

            consume_task: asyncio.Task = asyncio.create_task(_consume_gen())

            # Now send ctx request — gen server has received its request
            try:
                await self._ctx_client.send_request(
                    ctx_req,
                    server=ctx_server,
                    hooks=hooks,
                    req_id=disagg_request_id,
                )
            except Exception:
                consume_task.cancel()
                try:
                    await consume_task
                except (asyncio.CancelledError, Exception):
                    pass
                raise

            async def _yield_from_queue():
                try:
                    while True:
                        item = await queue.get()
                        if item is None:
                            break
                        if isinstance(item, Exception):
                            raise item
                        yield item
                finally:
                    if not consume_task.done():
                        consume_task.cancel()
                    try:
                        await consume_task
                    except asyncio.CancelledError:
                        pass

            return _yield_from_queue()
        else:
            # Non-streaming or no ctx needed: both HTTP POSTs fire eagerly
            # through generator consumption, so asyncio.gather works fine.
            tasks = []
            if need_ctx:
                tasks.append(
                    asyncio.create_task(
                        self._ctx_client.send_request(
                            ctx_req,
                            server=ctx_server,
                            hooks=hooks,
                            req_id=disagg_request_id,
                        )
                    )
                )
            tasks.append(
                asyncio.create_task(
                    self._gen_client.send_request(
                        gen_req,
                        server=gen_server,
                        hooks=hooks,
                        req_id=disagg_request_id,
                    )
                )
            )
            responses = await asyncio.gather(*tasks)
            return responses[-1]
