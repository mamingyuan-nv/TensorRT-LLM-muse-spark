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
"""The sm103 TEP8 step-input stager's block-offset copy over a target/draft ``KVCacheManagerV2``.

A unified cache whose life cycles mix page sizes (FP8 target, BF16 draft) has one attention-op
table per pool group. With ``MUSESPARK_OPEN_SM103_TEP8_PAGED_BLOCK_OFFSETS=1`` the stager writes
those tables itself (with or without the ``incremental_block_offsets`` memo), and with
``MUSESPARK_OPEN_TEP8_STAGE_OP_POOL_BLOCKS=1`` it snapshots the rows and writes every word. Either
way the device table must end bit for bit as the manager's own copy leaves it, step after step.
Unset, the stager declines the copy as before.
"""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep8 import (  # noqa: E501
    dispatch,
    levers,
    runtime,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep8.ops.runtime import (  # noqa: E501
    step_commit,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheLayerOwner,
    KVCacheLayerSpec,
    KVCacheManagerV2,
    Role,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

TOKENS_PER_BLOCK = 4
WINDOW = 2 * TOKENS_PER_BLOCK
MAX_SEQ_LEN = 64
SENTINEL = -7
# (request id, capacity, history length, dummy): one request far past the window, two
# inside it, a CUDA-graph padding dummy, and a mid-length one.
REQUESTS = ((11, 40, 36, False), (12, 8, 0, False), (13, 4, 0, True), (14, 24, 20, False))

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _layer_specs():
    target = KVCacheLayerSpec(
        global_layer_id=0,
        owner=KVCacheLayerOwner.TARGET,
        dtype=DataType.FP8,
        num_kv_heads=2,
        head_dim=16,
        buffer_roles=(Role.KEY, Role.VALUE),
        sliding_window_size=WINDOW,
    )
    specs = [
        replace(target, global_layer_id=i, sliding_window_size=None if i % 3 == 2 else WINDOW)
        for i in range(6)
    ]
    draft = replace(target, owner=KVCacheLayerOwner.DRAFT, dtype=DataType.BF16)
    return specs + [replace(draft, global_layer_id=6 + i) for i in range(2)]


@pytest.fixture
def manager():
    torch.cuda.init()
    manager = KVCacheManagerV2(
        KvCacheConfig(
            max_gpu_total_bytes=16 << 20,
            host_cache_size=0,
            enable_block_reuse=False,
            enable_swa_scratch_reuse=False,
        ),
        CacheType.SELF,
        num_layers=6,
        num_kv_heads=2,
        head_dim=16,
        tokens_per_block=TOKENS_PER_BLOCK,
        max_seq_len=MAX_SEQ_LEN,
        max_batch_size=4,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.FP8,
        layer_specs=_layer_specs(),
    )
    for request_id, capacity, history, dummy in REQUESTS:
        cache = manager._create_kv_cache(request_id, None, None, is_dummy=dummy)
        assert cache.resume(manager._stream.cuda_stream)
        assert cache.resize(capacity, history)
    # (window, FP8 pages), (window, BF16 pages), (full, FP8 pages).
    assert manager._attention_op_pool_groups is not None
    assert manager.num_attention_op_pools == 3
    try:
        yield manager
    finally:
        manager.shutdown()


@pytest.fixture(params=["paged", "op_pool"])
def mode(request, monkeypatch):
    """Which switch the process runs with (both are read at import; set here on the module)."""
    monkeypatch.setattr(step_commit, "PAGED_BLOCK_OFFSETS", request.param == "paged")
    monkeypatch.setattr(step_commit, "STAGE_OP_POOL_BLOCKS", request.param == "op_pool")
    monkeypatch.setattr(step_commit, "_OP_KERNELS", True)
    return request.param


def _table(manager):
    return torch.full(
        (manager.num_attention_op_pools, 6, 2, manager.max_blocks_per_seq),
        SENTINEL,
        dtype=torch.int32,
        device="cuda",
    )


def _native(manager, request_ids):
    dst = _table(manager)
    manager.copy_batch_block_offsets(dst, request_ids, 1, 0, len(request_ids))
    torch.cuda.synchronize()
    return dst


def _staged(manager, dst, request_ids, memo=None, counts=None, attn_metadata=None):
    stager = runtime._PrepareStager(
        step_commit.StepStaging(),
        Counter() if counts is None else counts,
        SimpleNamespace(),
        SimpleNamespace() if attn_metadata is None else attn_metadata,
        None,
        memo,
    )
    assert stager.block_offsets(manager, dst, request_ids, 1, 0, len(request_ids)), stager.declined
    # With the memo a step whose rows did not change records nothing, and there is nothing to launch.
    assert stager.staging.launch() == (stager.staging.num > 0)
    torch.cuda.synchronize()
    return stager


@cuda
def test_unset_declines_the_attention_op_tables(manager, monkeypatch):
    monkeypatch.setattr(step_commit, "PAGED_BLOCK_OFFSETS", False)
    monkeypatch.setattr(step_commit, "STAGE_OP_POOL_BLOCKS", False)
    monkeypatch.setattr(step_commit, "_OP_KERNELS", False)
    stager = runtime._PrepareStager(
        step_commit.StepStaging(), Counter(), SimpleNamespace(), SimpleNamespace(), None
    )
    assert not stager.block_offsets(manager, _table(manager), [11, 12, 13], 1, 0, 3)
    assert stager.declined == ["block offsets: layout or manager mode"]
    assert stager.staging.num == 0


@cuda
def test_staged_copy_is_the_native_copy(manager, mode):
    request_ids = [11, 12, 13]
    want = _native(manager, request_ids)
    dst = _table(manager)
    cols = _staged(manager, dst, request_ids).block_cols
    if mode == "paged":
        assert cols < manager.max_blocks_per_seq
    # The long request's windowed tables carry BAD_PAGE_INDEX inside the copied columns.
    assert (want[:, 0, :, :cols] == BAD_PAGE_INDEX).any()
    assert torch.equal(dst, want)


def _steps(manager):
    """A batch, the same batch again, a shorter request in the long request's row, that
    request grown, then the first batch back: the request ids of each step."""
    yield [11, 12, 13]
    yield [11, 12, 13]
    yield [14, 12, 13]
    assert manager.kv_cache_map[14].resize(32, 28)
    yield [14, 12, 13]
    yield [14, 12, 13]
    yield [11, 12, 13]


@cuda
@pytest.mark.parametrize("incremental", [False, True])
def test_every_step_leaves_the_native_table(manager, mode, incremental):
    if incremental and mode == "op_pool":
        pytest.skip("the op-pool staging copies every word; it has no memo")
    dst = _table(manager)
    memo = runtime._BlockOffsetsMemo() if incremental else None
    counts = Counter()
    meta = SimpleNamespace()
    for step, request_ids in enumerate(_steps(manager)):
        stager = _staged(manager, dst, request_ids, memo, counts, meta)
        assert torch.equal(dst, _native(manager, request_ids)), step
        # Steps 1 and 4 repeat the step before them: the memo copies nothing.
        assert (stager.staging.num == 0) == (incremental and step in (1, 4)), step
    if incremental:
        # The repeated steps re-copy nothing: every row of step 1 and of step 4 is unchanged.
        assert counts["block rows unchanged"] >= 2 * 3 * 3
        assert counts["block columns kept"] > 0


@cuda
@pytest.mark.parametrize("incremental", [False, True])
def test_in_server_check_counts_no_difference(manager, monkeypatch, incremental):
    """The check of ``MUSESPARK_OPEN_TEP8_STAGE_OP_POOL_BLOCKS_CHECK`` on the paged staging: the
    manager's own copy into a scratch table equals the staged one; a corrupted word is counted."""
    monkeypatch.setattr(step_commit, "PAGED_BLOCK_OFFSETS", True)
    monkeypatch.setattr(step_commit, "_OP_KERNELS", True)
    monkeypatch.setattr(runtime, "_OP_POOL_CHECK", True)
    monkeypatch.setattr(runtime, "_OP_POOL_CHECK_STATE", {})
    dst = _table(manager)
    memo = runtime._BlockOffsetsMemo() if incremental else None
    meta = SimpleNamespace()
    steps = 0
    for request_ids in _steps(manager):
        stager = _staged(manager, dst, request_ids, memo, Counter(), meta)
        assert stager._op_pool_check is not None
        runtime._op_pool_compare(*stager._op_pool_check)
        steps += 1
    torch.cuda.synchronize()
    assert runtime._OP_POOL_CHECK_STATE["counts"].tolist() == [steps, 0]
    dst[1, 0, 1, 0] += 1
    runtime._op_pool_compare(*stager._op_pool_check)
    torch.cuda.synchronize()
    assert runtime._OP_POOL_CHECK_STATE["counts"].tolist() == [steps + 1, 1]


def test_table_runs_equals_changed_runs_row_by_row():
    rng = np.random.default_rng(7)
    by_rows, at_once = runtime._BlockOffsetsMemo(), runtime._BlockOffsetsMemo()
    tables, seqs = 3, 5
    for step in range(60):
        n = int(rng.integers(0, 12))
        pages = rng.integers(-1, 4, size=(tables, seqs, n)).astype(np.int32)
        keys = np.zeros((tables, seqs, 3), dtype=np.int64)
        keys[..., 0] = rng.integers(0, 2, size=seqs)[None, :]
        keys[..., 1] = 2
        keys[..., 2] = rng.integers(0, 2, size=tables)[:, None]
        if step % 17 == 16:
            by_rows.forget()
            at_once.forget()
        want_w = np.array(
            [
                [-1 if by_rows.width(t, q) is None else by_rows.width(t, q) for q in range(seqs)]
                for t in range(tables)
            ]
        )
        want_r = [
            [
                by_rows.changed_runs(t, q, *(int(v) for v in keys[t, q]), pages[t, q])
                for q in range(seqs)
            ]
            for t in range(tables)
        ]
        widths, runs = at_once.table_runs(keys, pages)
        assert np.array_equal(widths, want_w), step
        assert runs == want_r, step


def _deployment(arena):
    return SimpleNamespace(arena=arena, sm=103, facts=SimpleNamespace(kv_defer_close=False))


@pytest.mark.parametrize("value, excluded", [(None, True), ("0", True), ("1", False)])
def test_paged_arena_keeps_the_lever_only_with_the_switch(monkeypatch, value, excluded):
    if value is None:
        monkeypatch.delenv(dispatch.PAGED_BLOCK_OFFSETS_ENV, raising=False)
    else:
        monkeypatch.setenv(dispatch.PAGED_BLOCK_OFFSETS_ENV, value)
    served = frozenset({"incremental_block_offsets"})
    rules = dispatch.structural_rules(served, _deployment(levers.Arena.PAGED))
    assert ("incremental_block_offsets" in rules.exclusions) is excluded
    dense = dispatch.structural_rules(served, _deployment(levers.Arena.DENSE))
    assert "incremental_block_offsets" not in dense.exclusions


def test_both_switches_refuse_to_import(tmp_path):
    import os
    import subprocess
    import sys

    env = dict(
        os.environ,
        MUSESPARK_OPEN_TEP8_STAGE_OP_POOL_BLOCKS="1",
        MUSESPARK_OPEN_SM103_TEP8_PAGED_BLOCK_OFFSETS="1",
    )
    proc = subprocess.run(
        [sys.executable, "-c", f"import {step_commit.__name__}"],
        env=env,
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert proc.returncode != 0
    assert "set one of them" in proc.stderr
