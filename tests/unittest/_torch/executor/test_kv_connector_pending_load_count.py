# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ROUND2 section 1: ``KvCacheConnectorManager.count_scheduled_requests_pending_load``.

The executor pads an attention-DP rank whose whole scheduled batch the connector will park on asynchronous prefix loads,
so the count must equal, before ``prepare_resources``, what ``take_scheduled_requests_pending_load`` removes after it.
Checked here with the reservation fixtures of test_kv_connector_reservations.py: the count made right after the
reservation (the scheduling point) equals the number of requests the take removes once the reservations are accepted
(the ``prepare_resources`` point), for async, sync and absent reservations, mixed batches, and loads already in flight.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

pytestmark = pytest.mark.cpu_only

_spec = importlib.util.spec_from_file_location(
    "_kv_reservations", Path(__file__).with_name("test_kv_connector_reservations.py"))
_res = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_res)
manager = _res.manager  # the fixture


def _req(request_id):
    return SimpleNamespace(
        request_id=request_id,
        state=_res.LlmRequestState.CONTEXT_INIT,
        cache_salt="tenant",
        get_tokens=lambda beam: list(range(128)),
    )


def _batch(*reqs):
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = list(reqs)
    return batch


def _accept_and_take(manager, batch, reserved):
    """What prepare_resources + _kv_connector_start_batch do to the take's inputs: accept every reservation of the batch
    (the scheduler-output build in between reads but does not change them), then take the parked requests; returns how
    many the take removed."""
    for req in reserved:
        manager.accept_prefix_load(req, 32, 96, [[10, 11, 12], [20, -1, 22]])
    before = len(batch.context_requests)
    manager.take_scheduled_requests_pending_load(batch)
    return before - len(batch.context_requests)


@pytest.mark.parametrize("is_async, expected", [(True, 1), (False, 0)])
def test_the_count_before_prepare_equals_what_the_take_removes(manager, is_async, expected):
    manager.scheduler.is_async = is_async
    req = _req(7)
    manager.reserve_prefix(req, 32)
    batch = _batch(req)
    assert manager.count_scheduled_requests_pending_load(batch) == expected
    assert _accept_and_take(manager, batch, [req]) == expected


def test_a_request_without_a_reservation_is_not_counted(manager):
    batch = _batch(_req(7))
    assert manager.count_scheduled_requests_pending_load(batch) == 0
    assert _accept_and_take(manager, batch, []) == 0


def test_a_mixed_batch_counts_only_the_async_reservations(manager):
    parked, computing = _req(7), _req(8)
    manager.reserve_prefix(parked, 32)
    batch = _batch(parked, computing)
    assert manager.count_scheduled_requests_pending_load(batch) == 1
    assert _accept_and_take(manager, batch, [parked]) == 1
    assert batch.context_requests == [computing]


def test_a_request_already_loading_asynchronously_is_counted(manager):
    req = _req(7)
    manager.reserve_prefix(req, 32)
    _accept_and_take(manager, _batch(req), [req])
    # Scheduled again while its accepted async load is still in flight: the take would park it again.
    again = _batch(req)
    assert manager.count_scheduled_requests_pending_load(again) == 1
    manager.take_scheduled_requests_pending_load(again)
    assert again.context_requests == []


def test_capacity_only_counts_nothing(manager):
    req = _req(7)
    manager.reserve_prefix(req, 32)
    manager.capacity_only = True
    assert manager.count_scheduled_requests_pending_load(_batch(req)) == 0
