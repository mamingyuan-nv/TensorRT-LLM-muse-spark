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
"""Unit tests for lending a context rank's spare HBM to the Mooncake pool (TRTLLM_MOONCAKE_STORE_LEND_HBM).

What matters is when and how much, and that nothing changes when the switch is off: the connector runs on every
context rank. Runs without Mooncake and without a GPU: the store is an in-process fake, the device's memory readings
and the buffer allocator are stood in for, and the mount API (`device_segment`, built separately) is a stub module.
"""

import ast
import contextlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import (
    KvCacheBufferRef,
    KvCacheLayerGroupLayout,
    KvCacheLayout,
    KvCacheRegion,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import hbm_lend
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.hbm_lend import (
    DeviceBuffer,
    DeviceMemory,
    HbmLender,
    LendSettings,
    plan_lend_bytes,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import (
    MooncakeStoreConnectorWorker,
)

pytestmark = pytest.mark.cpu_only

GIB = 1 << 30
MIB = 1 << 20
TOKENS_PER_BLOCK = 4
#: The rank's device as the fakes report it; anything but 0, so a lend on torch's default device shows.
DEVICE = 3
DEVICE_SEGMENT_MODULE = "tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.device_segment"
LEND_ENVS = (
    hbm_lend.LEND_HBM_ENV,
    hbm_lend.LEND_HBM_RESERVE_GIB_ENV,
    hbm_lend.LEND_HBM_GIB_ENV,
    hbm_lend.LEND_HBM_MIN_GIB_ENV,
    hbm_lend.LEND_HBM_ALLOCATOR_ENV,
    hbm_lend.LEND_HBM_WATCH_S_ENV,
    hbm_lend.LEND_HBM_GUARD_MIB_ENV,
)


# ---- fakes ----


class FakeStore:
    """The store calls a worker makes with no traffic, recording when it is closed."""

    def __init__(self, events):
        self.events = events
        self.closed = False
        self.workers = []

    def register_buffer(self, address, size):
        return 0

    def batch_is_exist(self, keys):
        return [0] * len(keys)

    def close(self):
        self.closed = True
        self.events.append(("close",))


class FakeDevice:
    """Free memory as the worker's device reports it, and the buffers lent out of it."""

    def __init__(self, events, free=100 * GIB, total=276 * GIB):
        self.events = events
        self.free = free
        self.total = total
        self.reads = []
        self.peak_resets = []
        self.allocations = []
        self.fail_allocation = None

    def read(self, device_index, synchronize=False):
        self.reads.append((device_index, synchronize))
        return DeviceMemory(
            free=self.free,
            total=self.total,
            torch_allocated=165 * GIB,
            torch_reserved=170 * GIB,
            torch_peak_reserved=175 * GIB,
        )

    def allocator(self):
        device = self

        class Allocator:
            name = "cudamalloc"

            def allocate(self, size, device_index):
                if device.fail_allocation is not None:
                    raise device.fail_allocation
                ptr = 0x7F0000000000 + len(device.allocations) * (1 << 40)
                device.allocations.append((size, device_index))
                device.free -= size

                def release():
                    device.free += size
                    device.events.append(("free", ptr))

                return DeviceBuffer(ptr, size, device_index, self.name, release)

        return Allocator()


class FakeMountApi:
    """`device_segment` as the contract states it: mount(store, ptr, size, device) -> handle; unmount(handle)."""

    def __init__(self, events):
        self.events = events
        self.mounts = []
        self.unmounts = []
        self.fail_mount = None
        self.fail_unmount = None
        #: Called inside mount with the arguments, to look at the worker's state at that moment.
        self.on_mount = None

    def mount_device_segment(self, store, ptr, size, device_index):
        if self.on_mount is not None:
            self.on_mount(store, ptr, size, device_index)
        if self.fail_mount is not None:
            raise self.fail_mount
        handle = ("segment", ptr)
        self.mounts.append((store, ptr, size, device_index))
        self.events.append(("mount", ptr, size, device_index))
        return handle

    def unmount_device_segment(self, handle):
        if self.fail_unmount is not None:
            raise self.fail_unmount
        self.unmounts.append(handle)
        self.events.append(("unmount", handle))


@pytest.fixture
def events():
    return []


@pytest.fixture
def store_config(tmp_path, monkeypatch):
    path = tmp_path / "mooncake.json"
    path.write_text(
        json.dumps(
            {
                "metadata_server": "http://127.0.0.1:8080/metadata",
                "master_server_address": "127.0.0.1:50051",
                "protocol": "tcp",
                "device_name": "",
                "global_segment_size": "1GiB",
                "local_buffer_size": "256MiB",
                "model_key": "test-model",
            }
        )
    )
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(path))
    for name in LEND_ENVS:
        monkeypatch.delenv(name, raising=False)
    return path


@pytest.fixture
def budget_calls():
    return []


@pytest.fixture
def fake_store(monkeypatch, events, budget_calls):
    store = FakeStore(events)
    monkeypatch.setattr(worker_module, "_open_store", lambda _config: (store, "10.0.0.1"))
    monkeypatch.setattr(
        worker_module,
        "validate_node_budget",
        lambda config, **kwargs: budget_calls.append((config.global_segment_size, kwargs)),
    )
    yield store
    for worker in store.workers:
        worker.shutdown()
    worker_module._LOCAL_WORKER = None
    worker_module._LOCAL_WORKER_READY.clear()


@pytest.fixture
def device(monkeypatch, events):
    fake = FakeDevice(events)
    monkeypatch.setattr(hbm_lend, "_read_device_memory", fake.read)
    monkeypatch.setattr(hbm_lend, "_reset_torch_peaks", fake.peak_resets.append)
    # The worker captures no device on a host without CUDA; the lend then asks torch, which this stands in for.
    # On a GPU host the worker would capture torch's real current device (0) instead of DEVICE, so the tests
    # see a host without CUDA wherever they run.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        hbm_lend, "_resolve_device", lambda index: DEVICE if index is None else index
    )
    monkeypatch.setitem(hbm_lend.ALLOCATORS, "cudamalloc", fake.allocator)
    return fake


@pytest.fixture
def mount_api(monkeypatch, events):
    api = FakeMountApi(events)
    module = types.ModuleType(DEVICE_SEGMENT_MODULE)
    module.mount_device_segment = api.mount_device_segment
    module.unmount_device_segment = api.unmount_device_segment
    monkeypatch.setitem(sys.modules, DEVICE_SEGMENT_MODULE, module)
    return api


@pytest.fixture
def logged_warnings(monkeypatch):
    """Every WARNING the connector logs, as text (the logger is one object shared by every module)."""
    logged = []
    monkeypatch.setattr(
        hbm_lend.logger, "warning", lambda message, *_a, **_k: logged.append(str(message))
    )
    return logged


def make_layout(num_slots=8):
    region = KvCacheRegion(
        base=0x1000,
        size=64,
        stride=64,
        num_slots=num_slots,
        buffers=(KvCacheBufferRef(layer_id=0, role="key"),),
    )
    group = KvCacheLayerGroupLayout(
        layer_group_id=0, layer_ids=(0,), window_size=None, regions=(region,)
    )
    return KvCacheLayout(tokens_per_block=TOKENS_PER_BLOCK, groups=(group,))


def make_llm_args():
    return SimpleNamespace(
        model="/models/test-model",
        kv_cache_config=SimpleNamespace(tokens_per_block=TOKENS_PER_BLOCK),
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        context_parallel_size=1,
        sparse_attention_config=None,
        kv_connector_config=SimpleNamespace(
            connector="mooncake-store", mooncake_store=SimpleNamespace(run_dir=None)
        ),
    )


@contextlib.contextmanager
def make_worker(fake_store, *, register=True):
    """A worker shut down before the test's call phase ends (its save thread is a thread-leak check's business)."""
    worker = MooncakeStoreConnectorWorker(make_llm_args())
    fake_store.workers.append(worker)
    try:
        if register:
            worker.register_kv_cache_layout(make_layout())
        yield worker
    finally:
        worker.shutdown()


def lend_warnings(logged):
    return [message for message in logged if "HBM" in message]


# ---- off ----


@pytest.mark.parametrize("value", [None, "0", "", "true", "yes"])
def test_off_is_a_strict_no_op(
    store_config, fake_store, device, mount_api, logged_warnings, monkeypatch, value, events
):
    """Off (anything but "1") reads no device memory, allocates nothing and mounts nothing, at any stage."""
    if value is not None:
        monkeypatch.setenv(hbm_lend.LEND_HBM_ENV, value)
    lend_calls = []
    monkeypatch.setattr(
        worker_module.HbmLender, "lend", classmethod(lambda *args, **kwargs: lend_calls.append(1))
    )
    with make_worker(fake_store) as worker:
        assert worker._hbm_lender is None
        worker.get_finished([], [])
    assert lend_calls == []
    assert device.reads == [] and device.allocations == [] and device.peak_resets == []
    assert mount_api.mounts == [] and mount_api.unmounts == []
    assert events == [("close",)]
    assert lend_warnings(logged_warnings) == []


def test_lending_does_not_change_the_host_memory_budget(
    store_config, fake_store, device, mount_api, budget_calls, monkeypatch
):
    """The node budget counts host memory only; lent HBM is device memory and must not enter it."""
    with make_worker(fake_store) as worker:
        assert worker._hbm_lender is None
    monkeypatch.setenv(hbm_lend.LEND_HBM_ENV, "1")
    with make_worker(fake_store) as worker:
        assert worker._hbm_lender is not None
    # Checked once per worker, at construction, with the same claim either way.
    assert len(budget_calls) == 2
    assert budget_calls[0] == budget_calls[1]


# ---- on ----


@pytest.mark.parametrize(
    "free, cap_gib, expected",
    [
        # free - reserve (8 GiB), rounded down to 2 MiB.
        (100 * GIB + 3 * MIB, None, 92 * GIB + 2 * MIB),
        # The cap binds.
        (100 * GIB, "32", 32 * GIB),
        # The cap does not bind: free - reserve is less.
        (30 * GIB, "32", 22 * GIB),
    ],
)
def test_on_mounts_once_with_the_computed_size_after_the_layout_is_registered(
    store_config,
    fake_store,
    device,
    mount_api,
    logged_warnings,
    monkeypatch,
    free,
    cap_gib,
    expected,
):
    monkeypatch.setenv(hbm_lend.LEND_HBM_ENV, "1")
    if cap_gib is not None:
        monkeypatch.setenv(hbm_lend.LEND_HBM_GIB_ENV, cap_gib)
    device.free = free
    seen = {}

    def on_mount(store, ptr, size, device_index):
        worker = fake_store.workers[-1]
        # The hook is the end of registration: addressing exists and the save thread runs.
        seen["registered"] = worker.is_registered
        seen["save_threads"] = [thread.is_alive() for thread in worker._save_threads]

    mount_api.on_mount = on_mount
    with make_worker(fake_store, register=False) as worker:
        # Nothing at construction: warmup has not run yet when the executor builds the worker.
        assert mount_api.mounts == [] and device.reads == []
        worker.register_kv_cache_layout(make_layout())

        assert len(mount_api.mounts) == 1
        store, ptr, size, device_index = mount_api.mounts[0]
        assert store is fake_store
        assert size == expected
        assert device_index == DEVICE
        assert device.allocations == [(expected, DEVICE)]
        assert worker._hbm_lender is not None and worker._hbm_lender.lent_bytes == expected
        assert seen == {"registered": True, "save_threads": [True]}
        # The sizing read synchronizes the device first.
        assert device.reads[0] == (DEVICE, True)
        # The watch is on by default, so the peaks are reset at the lend.
        assert device.peak_resets == [DEVICE]
        (line,) = [message for message in lend_warnings(logged_warnings) if "lent" in message]
        assert f"lent {expected / GIB:.2f} GiB" in line and "reserve 8.00 GiB" in line
    assert len(mount_api.mounts) == 1


def test_too_little_free_memory_lends_nothing(
    store_config, fake_store, device, mount_api, logged_warnings, monkeypatch
):
    monkeypatch.setenv(hbm_lend.LEND_HBM_ENV, "1")
    device.free = 8 * GIB + 512 * MIB  # 0.5 GiB above the reserve, under the 1 GiB minimum
    with make_worker(fake_store) as worker:
        assert worker._hbm_lender is None
    assert device.allocations == [] and mount_api.mounts == []
    assert any("not lending HBM" in message and "minimum" in message for message in logged_warnings)


# ---- failures: a warning, never a crash ----


def test_a_failed_mount_frees_the_buffer_and_the_rank_serves_on(
    store_config, fake_store, device, mount_api, logged_warnings, monkeypatch, events
):
    monkeypatch.setenv(hbm_lend.LEND_HBM_ENV, "1")
    mount_api.fail_mount = RuntimeError("cannot register device memory")
    free_before = device.free
    with make_worker(fake_store) as worker:
        assert worker._hbm_lender is None
        assert worker.is_registered
        assert worker.get_finished([7], []) == ([7], [])
    assert len(device.allocations) == 1 and device.free == free_before
    assert mount_api.unmounts == []
    assert [event[0] for event in events] == ["free", "close"]
    assert any(
        "not lending HBM" in message and "cannot register device memory" in message
        for message in logged_warnings
    )


def test_a_failed_allocation_mounts_nothing(
    store_config, fake_store, device, mount_api, logged_warnings, monkeypatch
):
    monkeypatch.setenv(hbm_lend.LEND_HBM_ENV, "1")
    device.fail_allocation = RuntimeError("cuMemAlloc failed: CUDA_ERROR_OUT_OF_MEMORY")
    with make_worker(fake_store) as worker:
        assert worker._hbm_lender is None
    assert mount_api.mounts == []
    assert any(
        "not lending HBM" in message and "OUT_OF_MEMORY" in message for message in logged_warnings
    )


def test_a_build_without_the_mount_api_allocates_nothing(
    store_config, fake_store, device, logged_warnings, monkeypatch
):
    monkeypatch.setenv(hbm_lend.LEND_HBM_ENV, "1")

    def missing():
        raise ModuleNotFoundError(f"No module named {DEVICE_SEGMENT_MODULE!r}")

    monkeypatch.setattr(hbm_lend, "_device_segment_api", missing)
    with make_worker(fake_store) as worker:
        assert worker._hbm_lender is None
    assert device.allocations == [] and device.reads == []
    assert any(
        "not lending HBM" in message and "device_segment" in message for message in logged_warnings
    )


@pytest.mark.parametrize(
    "name, value",
    [
        (hbm_lend.LEND_HBM_RESERVE_GIB_ENV, "lots"),
        (hbm_lend.LEND_HBM_GIB_ENV, "-1"),
        (hbm_lend.LEND_HBM_ALLOCATOR_ENV, "malloc"),
    ],
)
def test_a_malformed_setting_lends_nothing(
    store_config, fake_store, device, mount_api, logged_warnings, monkeypatch, name, value
):
    monkeypatch.setenv(hbm_lend.LEND_HBM_ENV, "1")
    monkeypatch.setenv(name, value)
    with make_worker(fake_store) as worker:
        assert worker._hbm_lender is None
    assert device.allocations == [] and mount_api.mounts == []
    assert any("not lending HBM" in message and name in message for message in logged_warnings)


def test_an_unreadable_device_after_the_mount_still_keeps_the_lend(
    store_config, fake_store, device, mount_api, logged_warnings, monkeypatch, events
):
    """Once mounted, the segment is in the pool: the worker must hold it to unmount it, whatever fails next."""
    monkeypatch.setenv(hbm_lend.LEND_HBM_ENV, "1")
    reads = []

    def read(device_index, synchronize=False):
        reads.append(device_index)
        if len(reads) > 1:
            raise RuntimeError("cudaMemGetInfo failed")
        return device.read(device_index, synchronize)

    monkeypatch.setattr(hbm_lend, "_read_device_memory", read)
    with make_worker(fake_store) as worker:
        assert worker._hbm_lender is not None
        worker.get_finished([], [])  # the watch is off, so no further read
        assert len(reads) == 2
    assert [event[0] for event in events] == ["mount", "unmount", "close", "free"]


# ---- shutdown ----


def test_shutdown_unmounts_before_the_store_closes_and_frees_after(
    store_config, fake_store, device, mount_api, monkeypatch, events
):
    monkeypatch.setenv(hbm_lend.LEND_HBM_ENV, "1")
    free_before = device.free
    with make_worker(fake_store) as worker:
        (mount,) = mount_api.mounts
        ptr = mount[1]
        worker.shutdown()
        assert events == [
            ("mount", ptr, mount[2], DEVICE),
            ("unmount", ("segment", ptr)),
            ("close",),
            ("free", ptr),
        ]
        assert device.free == free_before
        assert worker._hbm_lender is None
        # Idempotent: the context manager's shutdown adds nothing.
    assert len(events) == 4


def test_a_failed_unmount_leaves_the_buffer_allocated(
    store_config, fake_store, device, mount_api, logged_warnings, monkeypatch, events
):
    """Freeing memory under a segment the pool may still address is worse than holding it until exit."""
    monkeypatch.setenv(hbm_lend.LEND_HBM_ENV, "1")
    mount_api.fail_unmount = RuntimeError("master unreachable")
    with make_worker(fake_store):
        pass
    assert [event[0] for event in events] == ["mount", "close"]
    assert fake_store.closed
    assert any(
        "unmounting" in message and "master unreachable" in message for message in logged_warnings
    )


def test_shutdown_leaves_the_segment_mounted_while_a_save_still_runs(
    store_config, fake_store, device, mount_api, monkeypatch, events
):
    """The existing early return (a save thread that would not stop) keeps the store open; the segment stays with it."""
    monkeypatch.setenv(hbm_lend.LEND_HBM_ENV, "1")
    with make_worker(fake_store) as worker:
        stuck = SimpleNamespace(is_alive=lambda: True, join=lambda timeout=None: None)
        real_threads = worker._save_threads
        worker._save_threads = [stuck]
        worker.shutdown()
        assert [event[0] for event in events] == ["mount"]
        assert worker._hbm_lender is not None
        worker._save_threads = real_threads
    assert [event[0] for event in events] == ["mount", "unmount", "close", "free"]


# ---- the watch line ----


def test_the_watch_samples_at_most_once_a_second_and_reports_every_interval(
    device, mount_api, monkeypatch, events
):
    infos = []
    monkeypatch.setattr(
        hbm_lend.logger, "info", lambda message, *_a, **_k: infos.append(str(message))
    )
    monkeypatch.setattr(hbm_lend.logger, "warning", lambda *_a, **_k: None)
    for name in LEND_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(hbm_lend.LEND_HBM_WATCH_S_ENV, "10")
    lender = HbmLender.lend(object(), rank=0, device_index=DEVICE)
    assert lender is not None
    reads_at_lend = len(device.reads)
    start = lender._next_sample  # the lend's own clock reading

    lender.maybe_report(now=start)  # first sample
    lender.maybe_report(now=start + 0.5)  # within a second: no read
    assert len(device.reads) == reads_at_lend + 1
    device.free -= 3 * GIB
    lender.maybe_report(now=start + 5)
    assert infos == []
    lender.maybe_report(now=start + 10)
    assert len(infos) == 1
    assert "lent 92.00 GiB" in infos[0] and "min 5.00 since the lend" in infos[0]
    assert lender.unmount()
    lender.free()
    assert [event[0] for event in events] == ["mount", "unmount", "free"]


# ---- sizing ----


def settings(reserve_gib=8.0, cap_gib=0.0, min_gib=1.0):
    return LendSettings(
        reserve_bytes=int(reserve_gib * GIB),
        cap_bytes=int(cap_gib * GIB),
        min_bytes=int(min_gib * GIB),
        allocator="cudamalloc",
        watch_s=0.0,
    )


def test_plan_lend_bytes():
    assert plan_lend_bytes(100 * GIB, settings()) == (92 * GIB, "")
    assert plan_lend_bytes(100 * GIB, settings(cap_gib=24))[0] == 24 * GIB
    assert plan_lend_bytes(100 * GIB + MIB, settings())[0] == 92 * GIB
    assert plan_lend_bytes(8 * GIB, settings())[0] == 0
    assert plan_lend_bytes(5 * GIB, settings())[0] == 0
    assert plan_lend_bytes(9 * GIB, settings(min_gib=0))[0] == GIB
    assert plan_lend_bytes(8 * GIB, settings(min_gib=0))[0] == 0
    size, why = plan_lend_bytes(8 * GIB + 512 * MIB, settings())
    assert size == 0 and "minimum" in why


def test_settings_read_the_documented_defaults(monkeypatch):
    for name in LEND_ENVS:
        monkeypatch.delenv(name, raising=False)
    defaults = LendSettings.from_env()
    assert defaults.reserve_bytes == 8 * GIB
    assert defaults.cap_bytes == 0
    assert defaults.min_bytes == GIB
    assert defaults.allocator == "cudamalloc"
    assert defaults.watch_s == 60.0


# ---- where the hook sits ----


def _calls_in(function: ast.FunctionDef, dotted: str):
    lines = []
    for node in ast.walk(function):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == dotted:
            lines.append(node.lineno)
    return lines


def _method(tree: ast.Module, class_name: str, method_name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    raise AssertionError(f"{class_name}.{method_name} not found")


def test_the_layout_is_registered_after_warmup():
    """The lend sizes itself at layout registration on the premise that warmup has already run.

    PyExecutor.__init__ warms the model up and only then attaches the connector, whose layout registration is where
    the lend happens. Should that order ever change, a lend would take the memory warmup and CUDA graph capture need.
    """
    pyexecutor_dir = Path(worker_module.__file__).resolve().parents[2]
    tree = ast.parse((pyexecutor_dir / "py_executor.py").read_text())
    init = _method(tree, "PyExecutor", "__init__")
    warmups = _calls_in(init, "self.model_engine.warmup")
    connector_inits = _calls_in(init, "self._maybe_init_kv_connector_manager")
    assert warmups and connector_inits
    assert max(warmups) < min(connector_inits)
    attach = _method(tree, "PyExecutor", "_maybe_init_kv_connector_manager")
    assert _calls_in(attach, "self.kv_connector_manager.worker.register_kv_cache_layout")


# ---- the default allocator, against a stand-in for the CUDA driver ----


class FakeDriver:
    """The cuda-python driver calls the cuMemAlloc allocator makes, recorded."""

    CUresult = SimpleNamespace(CUDA_SUCCESS=0)
    CUpointer_attribute = SimpleNamespace(CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL="DEVICE_ORDINAL")

    def __init__(self, base=0x7F0000100000, context_device=DEVICE, pointer_device=DEVICE):
        self.base = base
        self.context_device = context_device
        self.pointer_device = pointer_device
        self.calls = []

    def cuCtxGetCurrent(self):
        return 0, 0xC0

    def cuCtxGetDevice(self):
        return 0, self.context_device

    def cuMemAlloc(self, size):
        self.calls.append(("alloc", size))
        return 0, self.base

    def cuPointerGetAttribute(self, attribute, ptr):
        return 0, self.pointer_device

    def cuMemFree(self, ptr):
        self.calls.append(("free", ptr))
        return (0,)

    def cuCtxPushCurrent(self, context):
        self.calls.append(("push", context))
        return (0,)

    def cuCtxPopCurrent(self):
        self.calls.append(("pop",))
        return 0, 0xC0


@pytest.fixture
def fake_driver(monkeypatch):
    bindings = pytest.importorskip("cuda.bindings")
    driver = FakeDriver()
    monkeypatch.setattr(bindings, "driver", driver, raising=False)
    # The owning device is read through the device_segment extension, which the stand-in driver also answers.
    monkeypatch.setattr(hbm_lend, "_pointer_device", lambda ptr, device_index: driver.pointer_device)
    return driver


def test_the_default_allocator_does_not_trust_cuda_pythons_device_ordinal(fake_driver):
    """cuda-python 13.4.1 reports DEVICE_ORDINAL 0 for memory on any device (GB300 probe); the check must not use it."""
    fake_driver.cuPointerGetAttribute = lambda attribute, ptr: (0, 0)
    buffer = hbm_lend.make_allocator("cudamalloc").allocate(64 * MIB, DEVICE)
    assert buffer.device_index == DEVICE
    buffer.release()


def test_the_default_allocator_starts_the_range_on_a_2_mib_boundary(fake_driver):
    """cuMemAlloc promises 256 bytes of alignment; the mount refuses a range that does not start on 2 MiB."""
    size = 64 * MIB
    buffer = hbm_lend.make_allocator("cudamalloc").allocate(size, DEVICE)
    assert fake_driver.calls == [("alloc", size + hbm_lend.LEND_ALIGN_BYTES)]
    assert buffer.ptr % hbm_lend.LEND_ALIGN_BYTES == 0
    assert fake_driver.base <= buffer.ptr < fake_driver.base + hbm_lend.LEND_ALIGN_BYTES
    assert buffer.size == size and buffer.device_index == DEVICE
    buffer.release()
    # Freed through the allocation's own base, with the allocating context pushed for a thread that may lack it.
    assert fake_driver.calls[1:] == [("push", 0xC0), ("free", fake_driver.base), ("pop",)]


def test_the_default_allocator_refuses_another_device(fake_driver):
    fake_driver.context_device = 0
    with pytest.raises(RuntimeError, match="device 0"):
        hbm_lend.make_allocator("cudamalloc").allocate(64 * MIB, DEVICE)
    assert fake_driver.calls == []

    fake_driver.context_device = DEVICE
    fake_driver.pointer_device = 0
    with pytest.raises(RuntimeError, match="device 0"):
        hbm_lend.make_allocator("cudamalloc").allocate(64 * MIB, DEVICE)
    assert ("free", fake_driver.base) in fake_driver.calls


# ---- guard bands (diagnostic) ----


def test_guard_bands_are_not_mounted(store_config, fake_store, device, mount_api, monkeypatch):
    monkeypatch.setenv(hbm_lend.LEND_HBM_ENV, "1")
    monkeypatch.setenv(hbm_lend.LEND_HBM_GUARD_MIB_ENV, "64")
    filled = []
    monkeypatch.setattr(
        hbm_lend, "_device_view",
        lambda ptr, size: SimpleNamespace(fill_=lambda value: filled.append((ptr, size, value))),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    with make_worker(fake_store) as worker:
        lender = worker._hbm_lender
        (_store, ptr, size, _device) = mount_api.mounts[0]
        guard = 64 << 20
        assert (ptr, size) == lender.mounted_range == (lender._buffer.ptr + guard, lender._buffer.size - 2 * guard)
        assert filled == [
            (lender._buffer.ptr, guard, hbm_lend.GUARD_BYTE),
            (lender._buffer.ptr + lender._buffer.size - guard, guard, hbm_lend.GUARD_BYTE),
        ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_write_into_a_guard_band_is_reported_and_refilled(logged_warnings):
    guard = 2 << 20
    memory = torch.full((16 << 20,), hbm_lend.GUARD_BYTE, dtype=torch.uint8, device="cuda")
    buffer = hbm_lend.DeviceBuffer(memory.data_ptr(), memory.numel(), torch.cuda.current_device(), "test",
                                   lambda: None)
    settings = hbm_lend.LendSettings(reserve_bytes=0, cap_bytes=0, min_bytes=0, allocator="cudamalloc", watch_s=0.0)
    after = DeviceMemory(free=0, total=0, torch_allocated=0, torch_reserved=0, torch_peak_reserved=0)
    lender = hbm_lend.HbmLender(rank=0, buffer=buffer, handle=None, unmount=lambda h: None, settings=settings,
                                after=after)
    lender._guard = guard
    lender._check_guards()
    assert lender.guard_hits == 0
    memory[-guard + 100:-guard + 108] = 0x7F  # a foreign write into the high band
    lender._check_guards()
    assert lender.guard_hits == 1 and bool((memory[-guard:] == hbm_lend.GUARD_BYTE).all())
    assert any("GUARD HIT" in line and "8 bytes of the high guard band" in line for line in logged_warnings)
