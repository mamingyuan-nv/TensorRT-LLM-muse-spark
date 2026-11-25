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
"""kv_pool on CPU: the movers' ok verdicts to the directory merged per request (T11).

2221403's directory took 813,111 `verified` messages in six minutes, one per ~35-page check slice of a load, and did
nothing with an ok one but count it. A mover now merges a request's ok checks into one message -- `tasks`, `pages` --
at FLUSH_N of them or FLUSH_S after the first; a failed check still goes at once with its pages; the directory counts
the merged ones as before (verified_ok by task) and their pages."""

__extra_import_path__ = ["."]

import time

import pytest
from dataplane_fakes import load_kv_pool
from directory_fakes import Pool

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402


def test_a_requests_ok_checks_go_as_one_message_at_flush_n_or_flush_s(monkeypatch):
    sent = []
    ok = km._OkVerdicts(lambda op, f, p: sent.append((op, f)))
    for i in range(300):
        ok.add({"rid": "r1", "ok": True, "pages": 35})
    ok.add({"rid": "r2", "ok": True, "pages": 4})
    assert sent == [("verified", {"rid": "r1", "ok": True, "tasks": 256, "pages": 256 * 35})]
    ok.flush(due=True)  # (nothing past FLUSH_S yet)
    assert len(sent) == 1
    monkeypatch.setattr(km._OkVerdicts, "FLUSH_S", 0.0)
    ok.flush(due=True)
    assert sorted((f["rid"], f["tasks"], f["pages"]) for _, f in sent[1:]) == [("r1", 44, 44 * 35), ("r2", 1, 4)]
    assert ok.counts == {"merged_tasks": 301, "merged_messages": 3}


def test_the_server_merges_ok_verdicts_and_sends_a_failed_one_at_once():
    told = []
    server = km.MoverServer.__new__(km.MoverServer)  # (its directory reply alone: no socket, no rings)
    server._directory = lambda op, f, p: told.append((op, f))
    server._ok = km._OkVerdicts(lambda op, f, p: server._directory(op, f, p))
    reply = server._to_directory()[0]
    for _ in range(3):
        reply("verified", {"rid": "r1", "ok": True, "pages": 64, "meta": {"grants": [7]}}, b"")
    reply("verified", {"rid": "r1", "ok": False, "pages": 64, "mismatch": [3], "mismatch_pages": 1}, b"")
    reply("landed", {"rid": "r1", "ok": True, "task": 9, "land": True}, b"")
    assert [(op, f.get("mismatch")) for op, f in told] == [("verified", [3]), ("landed", None)]  # at once
    server._ok.flush()
    assert told[-1] == ("verified", {"rid": "r1", "ok": True, "tasks": 3, "pages": 192})


def test_the_directory_counts_merged_ok_checks_by_task_and_page():
    p = Pool()
    p.send({"op": "verified", "peer": "mv:m0", "rid": "r9", "ok": True, "tasks": 256, "pages": 8960})
    p.send({"op": "verified", "peer": "mv:m0", "rid": "r9", "ok": True, "pages": 35})  # (one, as before)
    assert p.d.counts["verified_ok"] == 257 and p.d.counts["verified_ok_pages"] == 8995
    assert p.d.counts["in_verified"] == 2
