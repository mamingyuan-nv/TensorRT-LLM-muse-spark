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
"""The directory decides alike in every process (kv_pool/directory.py `_OSet`, 9e85ebb302): the same inputs, the same
messages out, whatever the process's hash seed and its objects' addresses -- the sets its decisions walk (a segment's
units, an end's kids, the free-list bins, a landing's touched units, a hand-off's moving segments) iterate in the
order things were added, a load's sources sorted. The directory's native core (design 93) replays records against
it, so a decision that came from CPython's hash tables would be one it cannot make.

The worlds run in a child pytest of their own (this file's `test_child_digest`, the parent's plugins) under
PYTHONHASHSEED 0, 1 and 4242 -- and so their own addresses: the sha256 of every message the directory sent must be
the same."""

__extra_import_path__ = ["."]

import hashlib
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.cpu_only

CHILD_ENV = "KV_POOL_DETERMINISM_CHILD"
MARK = "[determinism digest]"


def test_child_digest():
    """(the child's: skipped in a normal run) every message of the plan, keep and unreadable worlds on two seeds, one
    sha256."""
    if os.environ.get(CHILD_ENV) != "1":
        pytest.skip("the child of test_the_directory_sends_the_same_messages_whatever_the_hash_seed")
    import test_kv_pool_directory_world as tw
    h, n = hashlib.sha256(), 0
    worlds = [tw.PLAN_WORLDS[k] for k in ("world", "pull_every_event", "lazy")] + [tw.KEEP, tw.UNREADABLE]
    for world in worlds:  # (the keep world's drops and demotes; the unreadable world's sources, I84)
        for seed in (2, 5):
            for dest, msg, payload in tw._plans(seed=seed, **world):
                h.update(dest.encode())
                h.update(msg.encode())
                h.update(payload)
                n += 1
    print(f"\n{MARK} {n} {h.hexdigest()}", flush=True)


def _plugins():
    """The parent's -p plugins and --noconftest (the local CPU harness's stand-ins), for the child."""
    out, argv = [], list(sys.argv)
    for i, a in enumerate(argv):
        if a == "-p" and i + 1 < len(argv) and argv[i + 1] != "no:cacheprovider":
            out += ["-p", argv[i + 1]]
        elif a.startswith("-p") and len(a) > 2:
            out.append(a)
        elif a == "--noconftest":
            out.append(a)
    return out


def test_the_directory_sends_the_same_messages_whatever_the_hash_seed():
    if os.environ.get(CHILD_ENV) == "1":
        pytest.skip("(the child runs test_child_digest alone)")
    outs = {}
    for seed in ("0", "1", "4242"):
        env = dict(os.environ, PYTHONHASHSEED=seed, **{CHILD_ENV: "1"})
        cmd = [sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", *_plugins(),
               f"{os.path.abspath(__file__)}::test_child_digest"]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900, cwd=os.getcwd())
        line = next((x for x in r.stdout.splitlines() if x.startswith(MARK)), None)
        assert r.returncode == 0 and line is not None, (r.stdout[-3000:], r.stderr[-3000:])
        outs[seed] = line[len(MARK):].strip()
    print(f"\n[determinism] {outs}")
    assert len(set(outs.values())) == 1, outs
