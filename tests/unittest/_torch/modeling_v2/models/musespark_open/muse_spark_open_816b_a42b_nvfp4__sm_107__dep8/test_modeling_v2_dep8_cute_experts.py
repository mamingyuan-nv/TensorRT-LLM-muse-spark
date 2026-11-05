# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``cute_experts`` on the CPU: the band and the K-form table, the chain's hand-off, the registration.

What is proven here, without a GPU:

* the band is a pure function of the dispatched rows (``ep_size x`` the round's maximum, agreed; the
  bucket under a prefill graph): 639 tokens per rank keep the TRTLLM-Gen runner, 640..8192 engage, a row
  count that is not a multiple of the EP size never engages;
* the bucket of a round is the expert runner's own tuning bucket (``expert_tactics``' rule), every
  bucket the band reaches has a K form, and every K-form bucket has a named tactic;
* ``Dep8MoE._d8_experts`` hands an engaged round to the call with the round's K forms and returns its
  triple untouched, and runs the TRTLLM-Gen runner with ``expert_tactics``' tactic otherwise;
* the registration: a load-hook path on ``flat_moe`` and ``expert_tactics``, installed right after
  ``expert_tactics``, needing the CuTe DSL; the layer refusal reads construction facts only.

The kernels are compared bit for bit with the TRTLLM-Gen runner by the op entry's GPU test
(``ops/moe/test_modeling_v2_cute_experts.py``).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    moe,
    weights,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    cute_experts as ce,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.expert_tactics.table import (  # noqa: E501
    EXPERT_TACTICS,
)

pytestmark = pytest.mark.cpu_only


def _rule(ep: int, rows: int) -> int:
    """The autotuner's bucket rule under attention DP (GCO:559-566, tune_max_num_tokens 8192)."""
    deflated = rows // ep
    b = 1
    while b * 2 <= deflated:
        b *= 2
    return min(max(1, b), 8192)


@pytest.mark.parametrize("tpr", [1, 2, 127, 128, 129, 255, 256, 511, 512, 639, 640, 767, 768, 1792, 3072, 4096, 8000, 8191, 8192])
def test_bucket_of_is_the_runner_rule(tpr):
    assert ce.bucket_of(tpr) == _rule(8, 8 * tpr)


def test_the_band_is_640_to_8192_tokens_per_rank():
    assert ce.k_forms(639) is None
    assert ce.k_forms(640) == ce.BUCKET_K_FORMS[512]
    assert ce.k_forms(8192) == ce.BUCKET_K_FORMS[8192]
    assert ce.k_forms(8193) is None
    for tpr in (128, 129, 256, 512):
        assert ce.k_forms(tpr) is None


def test_every_bucket_of_the_band_has_a_k_form_and_a_named_tactic():
    reached = {ce.bucket_of(t) for t in range(ce.MIN_TOKENS_PER_RANK, ce.MAX_TOKENS_PER_RANK + 1)}
    assert reached == set(ce.BUCKET_K_FORMS)
    assert set(ce.BUCKET_K_FORMS) <= set(EXPERT_TACTICS)
    for forms in ce.BUCKET_K_FORMS.values():
        assert set(forms) <= {64, 128}


def test_forms_reads_the_dispatched_rows_only():
    call = object.__new__(ce.CuteExpertCall)
    call.ep_size = 8
    assert call.forms(8 * 639) is None
    assert call.forms(8 * 640) == ce.BUCKET_K_FORMS[512]
    assert call.forms(8 * 8000) == ce.BUCKET_K_FORMS[4096]
    assert call.forms(8 * 8000 + 1) is None
    assert call.forms(0) is None


class _Call:
    def __init__(self):
        self.calls = []

    def forms(self, rows):
        return ce.k_forms(rows // 8) if rows % 8 == 0 else None

    def __call__(self, x_fp4, x_sf, ids, scales, forms):
        self.calls.append((x_fp4.shape[0], forms))
        return ["gemm2", None, "index"]


def _layer(cute, tactics):
    m = object.__new__(moe.Dep8MoE)
    m.__dict__.update(experts=SimpleNamespace(backend=SimpleNamespace()), _d8_cute=cute, _d8_tactics=tactics)
    return m


@pytest.mark.parametrize("tpr,engaged", [(32, False), (512, False), (639, False), (640, True), (1792, True), (8000, True)])
def test_the_chain_hands_an_engaged_round_to_the_call(monkeypatch, tpr, engaged):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        flat_moe,
    )

    runner_calls = []
    monkeypatch.setattr(flat_moe, "expert_arguments", lambda backend: {})
    monkeypatch.setattr(
        moe, "run_experts", lambda op, a, x, sf, ids, sc, tactic: runner_calls.append((x.shape[0], tactic)) or ["r"]
    )
    tactics = SimpleNamespace(tactic=lambda rows: EXPERT_TACTICS[_rule(8, rows)])
    cute = _Call()
    m = _layer(cute, tactics)
    rows = 8 * tpr
    x = torch.zeros(rows, 2, dtype=torch.uint8)
    out = m._d8_experts(x, torch.zeros(rows, 1), torch.zeros(rows, 8, dtype=torch.int32), torch.zeros(rows, 8))
    if engaged:
        assert out == ["gemm2", None, "index"]
        assert cute.calls == [(rows, ce.k_forms(tpr))]
        assert runner_calls == []
    else:
        assert out == ["r"]
        assert cute.calls == []
        assert runner_calls == [(rows, EXPERT_TACTICS[_rule(8, rows)])]


def test_without_the_path_the_chain_keeps_the_runner(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        flat_moe,
    )

    runner_calls = []
    monkeypatch.setattr(flat_moe, "expert_arguments", lambda backend: {})
    monkeypatch.setattr(moe, "run_experts", lambda op, a, x, sf, ids, sc, tactic: runner_calls.append(x.shape[0]) or ["r"])
    m = _layer(None, None)
    rows = 8 * 8000
    assert m._d8_experts(torch.zeros(rows, 2), None, torch.zeros(rows, 8, dtype=torch.int32), None) == ["r"]
    assert runner_calls == [rows]


def test_registration():
    path = dispatch._BY_NAME["cute_experts"]
    assert path.hook == "load"
    assert dispatch.closure({"cute_experts"}) == {"cute_experts", "flat_moe", "expert_tactics"}
    names = [name for name, _ in weights.LOAD_INSTALLERS]
    assert names.index("cute_experts") == names.index("expert_tactics") + 1
    assert "cute_experts" in dispatch.CUTE_DSL.needed_by
    needed = {p.requirement for p in dispatch.PRECONDITIONS if "cute_experts" in p.needed_by}
    assert needed == {dispatch.CUTE_DSL.requirement}


def _backend(**over):
    be = SimpleNamespace(
        num_slots=256,
        expert_size_per_partition=32,
        slot_start=96,
        w3_w1_weight=torch.empty(32, 8192, 2048, dtype=torch.uint8, device="meta"),
        w2_weight=torch.empty(32, 4096, 2048, dtype=torch.uint8, device="meta"),
        fc31_alpha=torch.ones(32),
        fc31_scale_c=torch.ones(32),
        fc2_alpha=torch.ones(32),
    )
    be.__dict__.update(over)
    return be


def _moe(be, hidden=4096, top_k=8):
    return SimpleNamespace(experts=SimpleNamespace(backend=be), expert_hidden_size=hidden, top_k=top_k)


def test_layer_refusal_reads_construction_facts():
    assert ce.refusal(_moe(_backend())) is None
    assert "expert hidden" in ce.refusal(_moe(_backend(), hidden=2048))
    assert "local" in ce.refusal(_moe(_backend(expert_size_per_partition=16)))
    assert "FC1 weight" in ce.refusal(_moe(_backend(w3_w1_weight=None)))
    assert "fc2_alpha" in ce.refusal(_moe(_backend(fc2_alpha=None)))
    assert "window" in ce.refusal(_moe(_backend(slot_start=17)))


def test_alphas_are_gate_then_output_scales():
    be = _backend(fc31_alpha=torch.arange(32.0), fc31_scale_c=torch.arange(32.0) + 100, fc2_alpha=torch.arange(32.0) * 2)
    fc1, fc2 = ce.alphas(be)
    assert fc1.dtype == fc2.dtype == torch.float32
    assert torch.equal(fc1[:32], torch.arange(32.0)) and torch.equal(fc1[32:], torch.arange(32.0) + 100)
    assert torch.equal(fc2, torch.arange(32.0) * 2)


def test_install_refuses_off_sm107_on_every_rank(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (10, 3))
    m = object.__new__(moe.Dep8MoE)
    with pytest.raises(ValueError, match="sm107"):
        ce.install([(1, m)], None)
    assert m.__dict__.get("_d8_cute") is None


def test_first_engagement_writes_one_in_use_line_and_changes_nothing(monkeypatch):
    """The engagement marker (S8 review R8 item 1): one INFO line on the path's first call per rank, log only."""
    from tensorrt_llm.logger import logger

    lines = []
    monkeypatch.setattr(logger, "info_once", lambda text, key=None: lines.append((text, key)))
    monkeypatch.setattr(ce, "_FIRST_USE_LOGGED", False)
    out = (torch.arange(6.0), torch.arange(3))
    seen = []

    def op(*args):
        seen.append(args)
        return out

    be = SimpleNamespace(slot_start=32, w3_w1_weight="w1", w3_w1_weight_scale="s1", w2_weight="w2", w2_weight_scale="s2")
    call = ce.CuteExpertCall(be, 8, op, "fc1", "fc2", layer=3)
    x = torch.zeros((8 * 1792, 4), dtype=torch.uint8)
    forms = call.forms(x.shape[0])
    first = call(x, "sf", "ids", "scales", forms)
    second = call(x, "sf", "ids", "scales", forms)
    assert first == second == [out[0], None, out[1]]
    assert seen[0] == seen[1] == (x, "sf", "ids", "scales", "w1", "s1", "w2", "s2", "fc1", "fc2", 32, 64, 128)
    assert lines == [
        (
            f"{dispatch.TAG} dep8 cute_experts in use: layer 3, 14336 dispatched rows (1792 tokens per rank), "
            "bucket 1024, K forms (FC1 64, FC2 128), eager",
            "musespark_open.dep8.cute_experts.first_use",
        )
    ]
    assert call.calls == 2 and ce._FIRST_USE_LOGGED
