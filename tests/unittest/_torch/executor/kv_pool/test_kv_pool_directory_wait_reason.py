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
"""kv_pool on CPU: a bind's `wait` says what its block waits for -- [first, wait_s, reason] (measurement only).

The context rank's timeline names the reason of a wait that timed out, so a readout tells the gen egress (1':
booked now, never a wait) from a chain moved off its rank (landing_gen) and the rest. reason: landing_ctx (a
context rank's own write not landed), landing_gen (on a generation rank, its gen_end not in: no readable copy), sig
(its writer's signature not in), window (the end's window not landed)."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import Pool, chain

pytestmark = pytest.mark.cpu_only


def test_landing_gen_a_chain_handed_off_its_gen_end_not_in():
    p = Pool()
    c = chain("r1", 8)
    p.prefill("r1", c)
    p.handoff("r1", c, 0)  # on gen0 now, no gen_end: no readable copy
    p.lookup("r2", chain("r1", 12, c))
    b, _ = p.bind("r2", 8)
    assert b["status"] == "wait" and b["wait"][0] == 0 and b["wait"][2] == "landing_gen"
    assert b["eta_s"] == b["wait"][1]


def test_landing_ctx_a_context_ranks_own_write_not_landed():
    p = Pool()
    c = chain("r1", 8)
    p.lookup("r1", c)
    b1, _ = p.bind("r1", 0, mode="copy")  # copy mode: the context rank writes [0, 8) into its arena
    assert b1["fa_write"]
    p.sign("r1", c, 0, 8)
    p.win("r1", b1["write"])
    p.handoff("r1", c, 0)  # (its FA writes not copied yet: still landing)
    p.lookup("r2", chain("r1", 12, c))
    b, _ = p.bind("r2", 8)
    assert b["status"] == "wait" and b["wait"][2] == "landing_ctx", b["wait"]


def test_sig_a_gen_held_chain_whose_writer_signature_is_not_in():
    p = Pool()
    c = chain("r1", 8)
    p.lookup("r1", c)
    b1, _ = p.bind("r1", 0)
    p.win("r1", b1["write"])
    p.handoff("r1", c, 0)
    p.gen_end("r1", 0, generation=7, pages={"1": list(range(100, 108))})
    p.lookup("r2", chain("r1", 12, c))
    b, _ = p.bind("r2", 8)
    assert b["status"] == "wait" and b["wait"] == [0, p.d.sig_eta_s, "sig"]


def test_window_an_ends_window_not_landed():
    p = Pool()
    c = chain("r1", 8)
    p.lookup("r1", c)
    b1, _ = p.bind("r1", 0)
    p.sign("r1", c, 0, 8)  # its window's write target given, never written
    p.handoff("r1", c, 0)
    p.land_all("r1")
    p.gen_end("r1")
    p.lookup("r2", chain("r1", 12, c))
    b, _ = p.bind("r2", 8)
    assert b["wait"] is not None and b["wait"][2] == "window", b
