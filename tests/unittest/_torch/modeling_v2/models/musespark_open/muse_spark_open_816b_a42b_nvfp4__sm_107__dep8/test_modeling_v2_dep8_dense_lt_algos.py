# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dep8 gen lever ``dense_lt_algos``: TunableOp lookup-only with GB300's cuBLASLt picks.

CPU: the table's entries, the install sequence on a stand-in TunableOp module (lookup only, nothing recorded or written,
the table read from a file that is gone afterwards), the refusals (another device, a refused file, an entry missing after
the read) and the construct hook. GPU (sm103): with the table loaded, the four decode sites at 192 / 232 rows and an
off-file shape are bitwise the run without TunableOp (the lab's gate, OCI 1729061, at the served shapes); round 8:
a sample of the 16-entry table (labs 1729860 / 1729894) and an off-file row count; round 13g: 22 entries (73a35ef).
"""

import os
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    gen_levers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    dense_lt_algos as lt,
)


class _Tunable:
    """Records the calls; ``read_file`` parses the file like TunableOp (validators skipped)."""

    def __init__(self, accept=True, drop=0):
        self.calls, self.table, self.accept, self.drop, self.paths = [], {}, accept, drop, []

    def enable(self, on):
        self.calls.append(("enable", on))

    def tuning_enable(self, on):
        self.calls.append(("tuning_enable", on))

    def record_untuned_enable(self, on):
        self.calls.append(("record_untuned_enable", on))

    def write_file_on_exit(self, on):
        self.calls.append(("write_file_on_exit", on))

    def read_file(self, path):
        self.paths.append(path)
        rows = lt.entries(open(path).read())
        for op, params, algo in rows[self.drop:]:
            self.table[(op, params)] = algo
        return self.accept

    def get_results(self):
        return [(op, params, algo, 0.05) for (op, params), algo in self.table.items()]


def test_the_table_holds_the_round_8_and_13g_picks():
    rows = lt.entries()
    assert len(rows) == 22
    shapes = {}
    for _, p, _ in rows:
        f = p.split("_")
        assert f[0] == "tn" and f[3] == "8192"
        shapes.setdefault(int(f[1]), set()).add(int(f[2]))
    assert shapes == {18432: {192, 232, 240}, 4096: {192, 216, 224, 232, 240, 248, 256}, 57344: {152, 168, 192, 232, 240},
                      202048: {168, 192, 232, 240, 248, 256}, 8192: {152}}
    assert len({p for _, p, _ in rows}) == 22
    assert all(op == "GemmTunableOp_BFloat16_TN" and algo.startswith("Gemm_Cublaslt_id_66_") and "_splitk_1_" in algo
               for op, _, algo in rows)
    assert "Validator,CUDA_DEVICE,10.3:NVIDIA GB300" in lt.RESULTS


def test_install_is_lookup_only_and_leaves_no_file():
    t = _Tunable()
    assert lt.install(tunable=t, capability=(10, 3)) == lt.entries()
    assert t.calls == [("enable", True), ("tuning_enable", False), ("record_untuned_enable", False),
                       ("write_file_on_exit", False)]
    assert t.paths and not os.path.exists(t.paths[0])


@pytest.mark.parametrize("cap", [(10, 7), (10, 0), (9, 0)])
def test_install_refuses_another_device(cap):
    t = _Tunable()
    with pytest.raises(ValueError, match="the table is GB300's"):
        lt.install(tunable=t, capability=cap)
    assert t.calls == []


def test_install_refuses_a_refused_file_or_a_missing_entry():
    with pytest.raises(ValueError, match="refused the GB300 results file"):
        lt.install(tunable=_Tunable(accept=False), capability=(10, 3))
    with pytest.raises(ValueError, match="entries not loaded"):
        lt.install(tunable=_Tunable(drop=1), capability=(10, 3))


def test_construct_installs_it_when_named(monkeypatch):
    calls = []
    monkeypatch.setattr(gen_levers, "install_dense_lt_algos", lambda: calls.append(1) or 4)
    assert "dense_lt_algos" in gen_levers.LEVERS
    model = SimpleNamespace(layers=[])
    got = gen_levers.construct_gen_levers(model, SimpleNamespace(spec_config=None), dispatch.NO_PATHS,
                                          environ={gen_levers.ENV: "dense_lt_algos"})
    assert got == ("dense_lt_algos",) and calls == [1]


def test_the_lever_installer_logs_and_counts():
    # 16 round-8 picks + 6 round-13g picks (73a35ef; this count stayed at 16 there: gates_r14g_a 1775045)
    assert gen_levers.install_dense_lt_algos(tunable=_Tunable(), capability=(10, 3)) == 22


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
                    reason="GB300 (sm103) only")
def test_gpu_bitwise_the_served_gemms_at_the_served_rows():
    import torch.cuda.tunable as tunable

    g = torch.Generator(device="cuda").manual_seed(5)
    cases = [(18432, 8192, 192), (18432, 8192, 232), (18432, 8192, 240), (4096, 8192, 192), (4096, 8192, 216),
             (4096, 8192, 248), (57344, 8192, 192), (202048, 8192, 240), (8192, 8192, 192), (18432, 8192, 208)]
    data = [(torch.randn(m, k, device="cuda", generator=g, dtype=torch.bfloat16),
             torch.randn(n, k, device="cuda", generator=g, dtype=torch.bfloat16) * 0.02) for n, k, m in cases]
    off = [torch.nn.functional.linear(x, w).clone() for x, w in data]
    was = tunable.is_enabled()
    try:
        gen_levers.install_dense_lt_algos()
        on = [torch.nn.functional.linear(x, w) for x, w in data]
        for a, b in zip(off, on):
            assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    finally:
        tunable.enable(was)
