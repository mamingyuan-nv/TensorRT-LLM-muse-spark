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
"""Where the executor, the scheduler and the KV cache manager call atrium. Every hook is a no-op unless
``TRTLLM_ATRIUM=1`` started a rank in this process (``active()`` is None otherwise).

| hook | caller | thread | what it does |
|---|---|---|---|
| ``setup`` | ``PyExecutor.__init__`` | executor | builds the rank (backend, arena, channel), starts its pool thread |
| ``on_new_requests`` | ``PyExecutor._fetch_and_activate_new_requests`` | executor | ctx: copies the prompt tokens, starts lookups |
| ``gate`` | ``KVCacheV2Scheduler._schedule_loop`` | executor | ctx: leaves out first chunks whose prefix has not landed |
| ``exec_chunk`` / ``exec_prefill_end`` | ``KVCacheManagerV2.update_context_resources`` | executor | ctx: snapshot copies before each commit; FA slots after the last |
| ``adopt`` | ``KVCacheManagerV2.free_resources`` | executor | both: a finished request's cache becomes a hold instead of closing |
| ``on_received`` | ``PyExecutor`` (gen receive complete) | executor | gen: the prompt KV arrived: claim it |
| ``holds_pages`` | scheduler deadlock check | executor | held pages come back by themselves |
"""

import os
import socket
from typing import Optional

import numpy as np

from . import enabled

__all__ = ["active", "adopt", "gate", "on_new_requests", "on_received", "setup", "shutdown"]

_active = None


def active():
    return _active


def _log():
    from tensorrt_llm.logger import logger

    return logger


def _dummy(req) -> bool:
    return any(getattr(req, n, False) is True for n in ("is_attention_dp_dummy", "is_dummy_request",
                                                         "is_cuda_graph_dummy", "is_dummy"))


def request_ref(req) -> str:
    """The id the ctx and the gen side share: the disaggregated request id (both executors use it as their request
    id), else this executor's id."""
    params = getattr(req, "py_disaggregated_params", None)
    rid = getattr(params, "disagg_request_id", None) if params is not None else None
    return str(rid if rid is not None else req.py_request_id)


def setup(executor) -> Optional[object]:
    """Start atrium on this rank (TRTLLM_ATRIUM=1). Raises if it is asked for and cannot run: a deployment with some
    ranks in and some out of the pool would serve wrong placements."""
    global _active
    if not enabled():
        return None
    timer = getattr(getattr(executor, "model_engine", None), "_warmup_timer", None)
    if getattr(timer, "purpose", "") == "memory_profiling":
        # the KV-cache estimation pass builds a throw-away executor first (py_executor_creator): atrium joins with the
        # final one only, or the directory would be built with this pass's pools and arena
        _log().info("[atrium] not started for the KV-cache estimation executor")
        return None
    if _active is not None:
        _log().warning("[atrium] a second executor in this process: the previous atrium rank is shut down first")
        shutdown()
    import torch

    from .backend import KvcmBackend
    from .client import ZmqChannel, resolve_address
    from .rank import AtriumRank, RankConfig

    role = os.environ.get("TRTLLM_ATRIUM_ROLE", "").strip()
    if role not in ("ctx", "gen"):
        raise ValueError(f"TRTLLM_ATRIUM=1 needs TRTLLM_ATRIUM_ROLE=ctx|gen, got {role!r}")
    kvcm = getattr(executor, "kv_cache_manager", None)
    if kvcm is None or not hasattr(kvcm, "kv_cache_map") or not hasattr(kvcm, "impl"):
        raise ValueError("TRTLLM_ATRIUM=1 needs the KV cache manager v2 (use_kv_cache_manager_v2: true)")
    if role == "ctx" and not getattr(kvcm, "enable_block_reuse", False):
        raise ValueError("TRTLLM_ATRIUM_ROLE=ctx needs enable_block_reuse: true (landings go through the reuse tree)")
    piece = os.environ.get("TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB", "")
    if role == "ctx" and piece != "512":
        _log().warning(f"[atrium] TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB={piece!r}: peer pool mappings need 512")
    device = torch.cuda.current_device()
    host = socket.gethostname()
    rank_id = int(getattr(getattr(executor, "dist", None), "rank", 0) or 0)
    name = f"{role}-{host}-gpu{device}-r{rank_id}"
    rewind = int(os.environ.get("TRTLLM_ATRIUM_REWIND_TOKENS", "1024"))
    gib, sizing = _arena_size(executor, host, device)
    be = KvcmBackend(kvcm, device, rewind, int(gib * (1 << 30)), numa=sizing["numa"],
                     win_frac=float(os.environ.get("TRTLLM_ATRIUM_HOST_WIN_FRAC", "0.25")))
    sizing["created_gib"] = round(be.arena.size / (1 << 30), 1) if be.arena is not None else 0.0
    sizing["shrunk"] = be.arena_shrunk
    _log().info(f"[atrium] {name}: host arena sizing {sizing}")
    if os.environ.get("TRTLLM_ATRIUM_NIC", "1") != "0":
        # RDMA over the NICs: peers read / write this process's arena; a ctx reads gen nodes' hosts into its pools
        try:
            be.nic_open(name, gpu_pools=role == "ctx")
            _log().info(f"[atrium] {name}: NIC agent on {be.nic.env['UCX_NET_DEVICES']} in {be.nic_open_s:.2f} s, "
                        f"registered {be.nic.registered_bytes()}")
        except Exception as exc:  # noqa: BLE001 - without it: no host -> host moves, gen hosts not read
            _log().warning(f"[atrium] {name}: no NIC agent ({exc!r}): gen nodes' hosts are not read, full hosts drop")
            be.nic = None
    addr = resolve_address(os.environ.get("TRTLLM_ATRIUM_SERVICE", ""))
    ch = ZmqChannel(addr, name)
    cfg = RankConfig(role, name, host, device, rank_id,
                     checksum=int(os.environ.get("TRTLLM_ATRIUM_CHECKSUM", "0")),
                     log_s=float(os.environ.get("TRTLLM_ATRIUM_LOG_S", "30")), log=_log(),
                     trace=os.environ.get("TRTLLM_ATRIUM_TRACE", "0") == "1",
                     gen_host_path=os.environ.get("TRTLLM_ATRIUM_GEN_HOST_PATH", "nic"))
    rank = AtriumRank(be, ch, cfg)
    rank.admit_wait_s = float(os.environ.get("TRTLLM_ATRIUM_ADMIT_WAIT_MS", "5")) / 1e3
    rank.admit_timeout_s = float(os.environ.get("TRTLLM_ATRIUM_ADMIT_TIMEOUT_S", "2"))
    if role == "ctx":
        rank.default_scope = _scope_default(kvcm)
        rank.prefetch_timeout_s = float(os.environ.get("TRTLLM_ATRIUM_PREFETCH_TIMEOUT_S", "30"))
        rank.ingress_on = os.environ.get("TRTLLM_ATRIUM_INGRESS", "1") != "0"
        dist = getattr(executor, "dist", None)
        if getattr(executor, "enable_attention_dp", False) and dist is not None and rank.ingress_on:
            # every ADP rank's atrium name, by ADP rank: the ingress (rank 0) names where a request is placed
            rank.adp_names = [str(x) for x in dist.tp_allgather(name)]
    _log().info(f"[atrium] {name}: role {role}, service {addr}, host arena {gib:.1f} GiB on NUMA {be.numa} "
                f"({be.arena_slots}), window blocks {be.window_blocks}, layout {be.describe()}")
    rank.start()
    _active = rank
    sched = getattr(executor, "scheduler", None)
    if sched is not None and hasattr(sched, "set_page_holder"):
        prev = getattr(sched, "_page_holder", None)
        sched.set_page_holder((lambda: rank.holds_pages() or prev()) if prev else rank.holds_pages)
    return rank


def _arena_size(executor, host: str, device: int):
    """This process's host arena (GiB) and how it was sized. Every process of the server reports its NUMA node's free
    memory at once (a TP allgather, symmetric: every rank runs setup), so the processes of one NUMA node split the
    same amount. With TRTLLM_ATRIUM_DROP_CACHE_PATHS (e.g. /model) the page cache of those files is evicted first:
    the model's weights stay cached on one NUMA node after loading."""
    from .backend import arena_gib, drop_page_cache, numa_free_bytes
    from .fabric import CuDriver

    numa = CuDriver().host_numa_of(device)
    out = {"numa": numa}
    paths = [p for p in os.environ.get("TRTLLM_ATRIUM_DROP_CACHE_PATHS", "").split(":") if p]
    if paths:
        out["dropped_gib"] = round(drop_page_cache(paths) / (1 << 30), 1)
    free = numa_free_bytes(numa)
    mine = (host, numa, free)
    dist = getattr(executor, "dist", None)
    infos = [mine]
    if dist is not None and getattr(dist, "tp_size", 1) > 1:
        infos = [tuple(x) for x in dist.tp_allgather(mine)]
    same = [x for x in infos if x[0] == host and x[1] == numa]
    out.update(numa_free_gib=round(min(x[2] for x in same) / (1 << 30), 1), on_numa=len(same))
    gib = arena_gib(min(x[2] for x in same), len(same))
    out["planned_gib"] = round(gib, 1)
    return gib, out


def shutdown() -> None:
    global _active
    rank, _active = _active, None
    if rank is not None:
        rank.stop()
        try:
            rank.ch.close()
        finally:
            rank.be.close()


def _tokens(req) -> np.ndarray:
    view = getattr(req, "get_tokens_view", None)
    if view is not None:
        return np.array(view(0), dtype=np.int32, copy=True)
    return np.asarray(req.get_tokens(0), dtype=np.int32)


def _salt(req) -> Optional[bytes]:
    parts = []
    if getattr(req, "lora_task_id", None) is not None:
        parts.append(b"lora:%d" % int(req.lora_task_id))
    if getattr(req, "cache_salt", None):
        parts.append(b"salt:" + str(req.cache_salt).encode())
    return b"|".join(parts) or None


def _scope(kvcm, req):
    from tensorrt_llm.runtime.kv_cache_manager_v2 import ReuseScope

    return ReuseScope(lora_id=getattr(req, "lora_task_id", None),
                      salt=kvcm._derive_reuse_salt(getattr(req, "cache_salt", None)))


def admit(rank, kvcm, req) -> None:
    if _dummy(req) or getattr(req, "is_generation_only_request", False) is True:
        return
    if rank.exec_known(req.py_request_id):
        return
    tokens = _tokens(req)
    prompt_len = int(getattr(req, "prompt_len", len(tokens)) or len(tokens))
    rank.exec_admit(req.py_request_id, request_ref(req), tokens[:prompt_len], prompt_len, _scope(kvcm, req),
                    _salt(req), bool(getattr(req, "is_context_only_request", False)))


def _scope_default(kvcm):
    from tensorrt_llm.runtime.kv_cache_manager_v2 import ReuseScope

    return ReuseScope(lora_id=None, salt=kvcm._derive_reuse_salt(None))


def on_enqueue(rank, executor, requests) -> None:
    """ctx server ingress (rank 0, as requests are taken in, before the executor fetches them): each context-only
    request is given its ADP rank now (``scheduling_params.attention_dp_rank``, relaxed: the router honours it while
    that rank has room) and its prefix lookup starts on that rank, so a hit has landed by the pass that fetches it.
    Requests with LoRA, a cache salt or multimodal input are left to the normal path."""
    if rank.role != "ctx" or not rank.ingress_on or not rank.ready or not rank.adp_names:
        return
    states = getattr(executor, "_atrium_states", None)
    room = None
    slots = getattr(executor, "_ctx_late_bind", 0)
    if slots and states is not None:
        from ..scheduler.adp_router import late_bind_room

        room = late_bind_room(states, slots, getattr(executor, "_ctx_late_bind_park", 0))
    for req in requests:
        try:
            params = getattr(req, "py_disaggregated_params", None)
            ref = getattr(params, "disagg_request_id", None) if params is not None else None
            if ref is None or getattr(params, "request_type", None) != "context_only":
                continue
            if (getattr(req, "lora_config", None) is not None or getattr(req, "cache_salt", None)
                    or getattr(req, "multimodal_input", None) is not None):
                continue
            tokens = getattr(req, "input_token_ids", None)
            if tokens is None or len(tokens) <= rank.tpb:
                continue
            tokens = np.asarray(tokens, dtype=np.int32)
            sp = getattr(req, "py_scheduling_params", None)
            target = getattr(sp, "attention_dp_rank", None) if sp is not None else None
            if target is None:
                target = rank.pick_rank(states, len(tokens), room)
                if sp is None:
                    from tensorrt_llm.scheduling_params import SchedulingParams

                    req.py_scheduling_params = SchedulingParams(attention_dp_rank=target, attention_dp_relax=True)
                else:
                    sp.attention_dp_rank = target
            if not 0 <= int(target) < len(rank.adp_names):
                continue
            rank.exec_ingress(str(ref), tokens, len(tokens), rank.adp_names[int(target)])
        except Exception as exc:  # noqa: BLE001 - the request goes the normal way
            rank.counters["ingress_error"] += 1
            _log().warning(f"[atrium] ingress: {exc!r}")


def on_new_requests(rank, executor, requests) -> None:
    if rank.role != "ctx":
        return
    kvcm = executor.kv_cache_manager
    for req in requests:
        admit(rank, kvcm, req)


def gate(rank, scheduler, active_requests, ctx_state_value, wait=True):
    """The scheduler's view of `active_requests` without the first chunks whose prefix is still landing (and, for up
    to TRTLLM_ATRIUM_ADMIT_WAIT_MS, whose lookup has not been answered)."""
    kvcm = scheduler.kv_cache_manager
    cand = []
    for r in active_requests:
        if (r.state_value == ctx_state_value and r.is_first_context_chunk and not _dummy(r)
                and r.py_request_id not in kvcm.kv_cache_map):
            if not rank.exec_known(r.py_request_id):
                admit(rank, kvcm, r)
            cand.append(r.py_request_id)
    if not cand:
        return active_requests
    pending = rank.exec_pending(cand, rank.admit_wait_s if wait else 0.0)
    if not pending:
        return active_requests
    return [r for r in active_requests if r.py_request_id not in pending]


def adopt(rank, kvcm, request, kv_cache) -> bool:
    """free_resources: True when atrium keeps the cache (the caller detaches it and does not close it)."""
    if _dummy(request):
        return False
    took = rank.exec_adopt(request.py_request_id, kv_cache)
    if took:
        kvcm.impl.clear_stats_excluded(request.py_request_id)
    return took


def on_received(rank, kvcm, request) -> None:
    if rank.role != "gen" or _dummy(request):
        return
    kv_cache = kvcm.kv_cache_map.get(request.py_request_id)
    if kv_cache is None:
        return
    prompt_len = int(getattr(request, "prompt_len", 0) or 0)
    rank.exec_received(request.py_request_id, request_ref(request), kv_cache, prompt_len)
