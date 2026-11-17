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
"""Startup gates for the Mooncake store connector.

Every rejection here is a configuration whose failure mode is a wrong answer
rather than a slow one: KV replayed without all of the state it was computed
with. Beam search and Mamba caches are rejected for all connectors in
`py_executor`, so they are not repeated here. Attention data parallelism is
accepted for this connector, which runs owner-local there (one scheduler and
worker per rank, rank-independent keys; `supports_attention_dp`).

Checks run at construction, before any request is admitted, so a bad deployment
fails at startup instead of after the first cache hit.
"""

import os
import time
from typing import TYPE_CHECKING, Optional, Tuple

from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from ..kv_cache_layout import KvCacheLayout
    from .config import MooncakeStoreConnectorConfig

__all__ = ["validate_layout", "validate_llm_args", "validate_node_budget"]

_GIB = 1 << 30

#: Host memory to leave unclaimed after the segments, covering page cache,
#: allocator arenas and the runtime's own host buffers, none of which are
#: accounted for below.
NODE_BUDGET_RESERVE_BYTES = 32 * _GIB


def validate_llm_args(llm_args: TorchLlmArgs) -> None:
    """Reject parallel and model configurations this connector cannot serve."""
    if llm_args.context_parallel_size > 1:
        raise NotImplementedError(
            "The mooncake-store connector does not support context parallelism. "
            "A stored page is keyed by the tokens it holds, but under context "
            "parallelism a rank holds a slice of the sequence rather than whole "
            "blocks of it, so the same key would name different bytes on "
            "different ranks."
        )

    if llm_args.pipeline_parallel_size > 1:
        raise NotImplementedError(
            "The mooncake-store connector does not support pipeline parallelism. "
            "Keys are namespaced per rank, so each stage would store only its own "
            "layers and a prefix hit would require every stage to agree; that path "
            "is untested. Run with tensor parallelism only."
        )

    if getattr(llm_args.kv_cache_config, "enable_swa_scratch_reuse", False):
        raise NotImplementedError(
            "The mooncake-store connector does not support "
            "kv_cache_config.enable_swa_scratch_reuse. The connector saves a "
            "sliding window's pages at the end of a prompt from the page indices "
            "the cache reported when it allocated them, and scratch reuse lets a "
            "prefill write a window block into a page it does not keep."
        )

    spec_config = getattr(llm_args, "speculative_config", None)
    recompute_tail = (
        getattr(spec_config, "context_recompute_tail", 0) if spec_config is not None else 0
    )
    if recompute_tail:
        raise NotImplementedError(
            "The mooncake-store connector does not support "
            "speculative_config.context_recompute_tail. The runtime trims a reserved prefix to leave that tail for "
            "the drafter after the lookup verified the sliding window at the full end, so the window the trimmed "
            "load needs was never checked against the store. Leave context_recompute_tail at 0."
        )

    # Only configs with an index-V cache declare the setting.
    sparse_config = llm_args.sparse_attention_config
    if sparse_config is not None and not getattr(sparse_config, "sparse_disable_index_value", True):
        raise NotImplementedError(
            "The mooncake-store connector requires "
            "sparse_attention_config.sparse_disable_index_value=True. The index-V "
            "cache is a plain tensor outside the KV cache manager's paged pools, "
            "so it is neither described to the connector nor transferred; a "
            "replayed prefix would carry index-K from the store alongside stale "
            "index-V. This is the same restriction disaggregated serving applies."
        )


def _available_host_memory() -> Optional[int]:
    """Host memory the kernel says is available, or `None` if unknowable.

    `MemAvailable` rather than free pages: weights read during startup fill the
    page cache, which a segment allocation reclaims but `SC_AVPHYS_PAGES` does
    not count, understating what is usable by hundreds of gigabytes.
    """
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    # "MemAvailable:   123456 kB"
                    return int(line.split()[1]) * 1024
    except (OSError, IndexError, ValueError):
        pass
    # Kernels before 3.14 and non-Linux hosts do not publish MemAvailable, so
    # fall back to free pages and keep the check conservative.
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
    except (ValueError, OSError):
        return None


#: Same switch as the engine's post-startup page-cache drop of the checkpoint (the image's KV host tier); the connector
#: honours it earlier, right before the segment is mounted.
DROP_PAGE_CACHE_ENV = "TRTLLM_KV_HOST_TIER_DROP_PAGE_CACHE"


def drop_checkpoint_page_cache(model_dir: str) -> Optional[Tuple[int, int, float]]:
    """Evict the checkpoint's file pages from the page cache (posix_fadvise DONTNEED) before the segment is mounted.

    `validate_node_budget` measures against `MemAvailable`, which counts the page cache the weight load just filled
    (~500 GiB of checkpoint on a GB300 node). Four ranks then mount and pin their segments at once (~436 GiB), so the
    kernel must reclaim ~200 GiB of file pages within the seconds of the mount; when it cannot keep up, the step is
    OOM-killed (OCI 1742958, 11-11: 4 oom_kill events 3 s after the mount, MemAvailable ~750 GiB). Dropping the pages
    first turns the claim into free memory. Pages still mapped by a process stay; the call is idempotent across the
    node's ranks. Returns (files, bytes, seconds), or None when `model_dir` is not a local directory.
    """
    if not model_dir or not os.path.isdir(model_dir):
        return None
    began = time.monotonic()
    files = total = 0
    for root, _, names in os.walk(model_dir):
        for name in names:
            path = os.path.join(root, name)
            try:
                fd = os.open(path, os.O_RDONLY)
            except OSError:
                continue
            try:
                total += os.fstat(fd).st_size
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                files += 1
            except OSError:
                pass
            finally:
                os.close(fd)
    return files, total, time.monotonic() - began


def validate_node_budget(
    config: "MooncakeStoreConnectorConfig",
    *,
    ranks_on_node: Optional[int] = None,
    available_bytes: Optional[int] = None,
    load_threads: int = 1,
    save_threads: int = 1,
    save_pinned_bytes: Optional[int] = None,
) -> None:
    """Reject a segment size this node cannot afford once every rank asks.

    Contribution is per rank but host DRAM is a per-node limit, so eight ranks
    at 160 GiB want 1280 GiB of a node that has around 956 GiB. Unchecked, that
    surfaces as the OOM killer minutes later rather than as a failed
    allocation. A server that lends nothing is still checked: its staging
    buffers are pinned either way. HBM lent to the pool
    (TRTLLM_MOONCAKE_STORE_LEND_HBM, hbm_lend.py) is device memory and is
    deliberately not part of this sum.

    Args:
        config: The resolved connector configuration.
        ranks_on_node: Ranks of this server sharing this physical node.
            Defaults to the local MPI communicator's size.
        available_bytes: Host memory to measure against. Defaults to the
            kernel's own figure.
        load_threads: Asynchronous loader threads per loading rank, each
            pinning a staging pool of its own.
        save_threads: Save threads per saving rank, each pinning a staging
            pool of its own.
        save_pinned_bytes: What a saving rank pins for saves when that is not
            one staging pool per save thread (copy-on-save's ring).
    """
    from tensorrt_llm._utils import local_mpi_size

    from .staging import MAX_STAGING_BUFFER_BYTES

    if ranks_on_node is None:
        try:
            ranks_on_node = max(1, local_mpi_size())
        except Exception:  # noqa: BLE001 - a missing communicator must not block startup
            ranks_on_node = 1

    segment_claim = ranks_on_node * max(0, config.global_segment_size)
    # Staging is pinned for the process's lifetime and comes out of the same
    # DRAM, so it belongs in the sum even when no segment is mounted. Loads get
    # a pool for the executor and one per asynchronous loader thread, saves
    # one per save thread, and a capacity-only rank opens none.
    directions = (1 + load_threads) * int(config.role.loads)
    per_rank = directions * MAX_STAGING_BUFFER_BYTES
    if config.role.saves:
        per_rank += save_threads * MAX_STAGING_BUFFER_BYTES if save_pinned_bytes is None else save_pinned_bytes
    staging_claim = ranks_on_node * per_rank

    claimed = segment_claim + staging_claim
    if claimed <= 0:
        return

    if available_bytes is None:
        available_bytes = _available_host_memory()
    if available_bytes is None:
        logger.warning(
            "mooncake-store: cannot read this node's available memory, so the "
            f"{claimed / _GIB:.1f} GiB the {ranks_on_node} rank(s) here claim "
            "for the pool is not checked against it."
        )
        return

    budget = available_bytes - NODE_BUDGET_RESERVE_BYTES
    if claimed <= budget:
        logger.warning(
            f"mooncake-store: {ranks_on_node} rank(s) on this node will claim "
            f"{claimed / _GIB:.1f} GiB of host memory for the pool, within the "
            f"{budget / _GIB:.1f} GiB available after a "
            f"{NODE_BUDGET_RESERVE_BYTES / _GIB:.0f} GiB reserve."
        )
        return

    affordable = (budget - staging_claim) // ranks_on_node
    if affordable > 0:
        remedy = (
            f"Lower segment_size to at most {affordable / _GIB:.1f} GiB, or run "
            f"fewer ranks per node."
        )
    else:
        remedy = (
            f"Lending nothing would not be enough: the {staging_claim / _GIB:.1f} "
            f"GiB of pinned staging buffers alone overruns the budget. Run fewer "
            f"ranks per node."
        )
    raise ValueError(
        f"mooncake-store: this node cannot afford what the pool is configured "
        f"to claim from it. {ranks_on_node} rank(s) here would lend "
        f"{config.global_segment_size / _GIB:.1f} GiB each and pin "
        f"{staging_claim / _GIB:.1f} GiB of staging between them, "
        f"{claimed / _GIB:.1f} GiB in total, but only "
        f"{available_bytes / _GIB:.1f} GiB is available and "
        f"{NODE_BUDGET_RESERVE_BYTES / _GIB:.0f} GiB of that is reserved for "
        f"weights and the runtime's own host buffers. {remedy} "
        f"Contribution is per rank, so a server's demand on its node grows "
        f"with its parallelism."
    )


def validate_layout(layout: "KvCacheLayout") -> None:
    """Reject KV cache geometries this connector cannot key correctly.

    Sliding-window groups are accepted. A page's bytes are fixed by the tokens
    up to and including its block, which its key already chains, so a stored
    page is never wrong for a request that shares the prefix. What a window
    changes is which pages exist: the scheduler saves a window's pages only at
    the end of each prompt, and a lookup resumes only where those are present.
    """
    if not layout.groups:
        raise ValueError(
            "The KV cache layout describes no layer groups, so there is nothing "
            "for the mooncake-store connector to transfer."
        )
