# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The opt-in lever ``draft_head_sampled`` of the sm103 TEP8 F11 target, on the host only (no torch).

``levers.py``, ``dispatch.py`` and ``drafter.py`` are loaded from their files, with the three
leaf modules ``dispatch`` imports stubbed for the load (``_router_index``, the communicator
and the logger); the compositions are ``modeling.py``'s composition statements run over that
``dispatch``. The tests pin:

* the registry: the lever builds on ``draft_head``, is opt-in (no default, no upstream rule),
  needs the head sampler's toolchain, and only the sm_103 F11 TEP8 composition lists it;
* unset (or ``off``), every plan of that composition is the plan without the lever, at every
  max batch, arena and switch set of the F11 points: the target builds what it built before;
* ``MUSESPARK_OPEN_LEVER_DRAFT_HEAD_SAMPLED=on`` adds exactly the lever; ``on`` without
  ``draft_head``, or on a composition that does not serve it, raises;
* ``drafter.adopt_drafter`` installs it right after ``draft_head`` and ``wide_draft_topk``,
  before ``fused_accept`` derives from the worker class, and only when the plan has it;
* the CUDA source it launches is the head sampler library's (one extension, one schema).
"""

from __future__ import annotations

import ast
import enum
import importlib
import re
import sys
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[7]
_FAMILY = _ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open"
_TARGET = _FAMILY / "muse_spark_open_816b_a42b_nvfp4__sm_103__tep8"
_PACKAGE = "_musespark_open_tep8_f11_draft_head_sampled_under_test"
_LEVER = "draft_head_sampled"
_F11_ENV = "MUSESPARK_OPEN_SM103_TEP8_F11"


class _Mode(str, enum.Enum):
    OFF = "off"
    AUTO = "auto"
    REQUIRE = "require"


class _Log:
    def __init__(self) -> None:
        self.records: list = []

    def info(self, message, *args, **kwargs) -> None:
        self.records.append(("info", str(message)))

    def warning(self, message, *args, **kwargs) -> None:
        self.records.append(("warning", str(message)))

    def debug(self, message, *args, **kwargs) -> None:
        self.records.append(("debug", str(message)))

    def error(self, message, *args, **kwargs) -> None:
        self.records.append(("error", str(message)))


class _Distributed:
    @classmethod
    def get(cls, mapping):
        raise AssertionError("no collective in these tests")


def _module(name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


def _load():
    stubs = {
        "tensorrt_llm._torch._experimental.modeling_v2._router_index": _module(
            "_router_index", ModelingV2Mode=_Mode
        ),
        "tensorrt_llm._torch.distributed.communicator": _module(
            "communicator", Distributed=_Distributed
        ),
        "tensorrt_llm.logger": _module("logger", logger=_Log()),
    }
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        package = types.ModuleType(_PACKAGE)
        package.__path__ = [str(_TARGET)]
        sys.modules[_PACKAGE] = package
        levers = importlib.import_module(f"{_PACKAGE}.levers")
        dispatch = importlib.import_module(f"{_PACKAGE}.dispatch")
        drafter = importlib.import_module(f"{_PACKAGE}.drafter")
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    return levers, dispatch, drafter


def _assigned(node) -> list:
    if isinstance(node, ast.Assign):
        return [target.id for target in node.targets if isinstance(target, ast.Name)]
    if isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name):
        return [node.target.id]
    return []


def _compositions(dispatch, extra_paths=frozenset(), wide_gemm_sites=()):
    """``modeling.py``'s composition statements run over ``dispatch``: ``(TARGET_PATHS, the
    sm_103 F11 TEP8 composition)``. ``extra_paths`` stands in for
    ``MUSESPARK_OPEN_SM103_TEP8_F11_EXTRA_PATHS``, ``wide_gemm_sites`` for
    ``MUSESPARK_OPEN_SM103_TEP8_WIDE_GEMMS``; every other debugging list is empty."""
    path = _TARGET / "modeling.py"
    wanted = re.compile(r"^(_(TEP|SM10|PREFETCH|DROP)\w*|TARGET_PATHS)$")
    body = [
        node
        for node in ast.parse(path.read_text()).body
        if _assigned(node) and all(wanted.match(name) for name in _assigned(node))
    ]

    def paths_from_env(name):
        if name == "MUSESPARK_OPEN_SM103_TEP8_F11_EXTRA_PATHS":
            return frozenset(extra_paths)
        return frozenset()

    namespace = {
        "_dispatch": dispatch,
        "_paths_from_env": paths_from_env,
        "_sm103_tep8_wide_gemm_sites": lambda: tuple(wide_gemm_sites),
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["TARGET_PATHS"], namespace["_SM103_TEP8_F11_TARGET"]


LEVERS, DISPATCH, DRAFTER = _load()
TARGET_PATHS, F11 = _compositions(DISPATCH)
#: The F11 points' own switch sets: the b16 point serves the wide draft top-k and window
#: attention and the wide GEMM sites; the b4 / b8 points neither.
F11_POINT_SWITCHES = {
    "plain": dict(),
    "b16 point": dict(
        extra_paths={"wide_draft_topk", "wide_drafter_window_attention"},
        wide_gemm_sites=("qkv", "pool", "unpool"),
    ),
}
KNOB = LEVERS.knob_name(_LEVER)


@pytest.fixture(autouse=True)
def f11_switch(monkeypatch):
    """The deployments below run under ``MUSESPARK_OPEN_SM103_TEP8_F11=1``, as the F11 points do."""
    monkeypatch.setenv(_F11_ENV, "1")


def _without_lever(composition):
    return DISPATCH.TargetPaths(
        served=composition.served - {_LEVER},
        topology=composition.topology,
        preconditions=composition.preconditions,
    )


def _table(composition, mbs, arena="windowed", role="gen", knobs=None):
    return DISPATCH.table_for({(103, 8): composition}, 103, 8, mbs, role, arena, knobs)


# --------------------------------------------------------------------------
# The registry
# --------------------------------------------------------------------------
def test_the_lever_builds_on_the_draft_head_and_is_opt_in():
    assert DISPATCH.DEPENDS_ON[_LEVER] == ("draft_head",)
    # A lever the composition lists explicitly, not a base path every TEP8 composition takes.
    assert _LEVER in DISPATCH.LEVER_NAMES and _LEVER not in DISPATCH.BASE_PATH_NAMES
    row = LEVERS.LEVERS[_LEVER]
    assert row.kind is LEVERS.Kind.FLAGGED
    assert row.stock is None and not row.requires and not row.conflicts and not row.params
    toolchain = [p for p in DISPATCH.PRECONDITIONS if "head sampler" in p.requirement]
    assert len(toolchain) == 1 and _LEVER in toolchain[0].needed_by


def test_only_the_sm103_f11_tep8_composition_serves_it():
    assert _LEVER in F11.served
    for key, composition in TARGET_PATHS.items():
        assert _LEVER not in composition.served, key
    for switches in F11_POINT_SWITCHES.values():
        _, composition = _compositions(DISPATCH, **switches)
        assert _LEVER in composition.served


# --------------------------------------------------------------------------
# Off: the plan of before
# --------------------------------------------------------------------------
@pytest.mark.parametrize("point", sorted(F11_POINT_SWITCHES))
@pytest.mark.parametrize("arena", ["dense", "windowed", "paged"])
@pytest.mark.parametrize("mbs", [1, 4, 8, 16, 32, None])
@pytest.mark.parametrize("knobs", [None, {KNOB: "off"}, {KNOB: "auto"}])
def test_unset_or_off_the_plan_is_the_plan_without_the_lever(point, arena, mbs, knobs):
    _, composition = _compositions(DISPATCH, **F11_POINT_SWITCHES[point])
    table = _table(composition, mbs, arena, knobs=knobs)
    before = _table(_without_lever(composition), mbs, arena)
    assert not table.on(_LEVER)
    assert table.decisions[_LEVER].source == ("knob" if knobs == {KNOB: "off"} else "default")
    assert table.paths() == before.paths()
    assert {
        name: (decision.on, decision.source, decision.why, dict(decision.params))
        for name, decision in table.decisions.items()
        if name != _LEVER
    } == {
        name: (decision.on, decision.source, decision.why, dict(decision.params))
        for name, decision in before.decisions.items()
    }
    assert table.warnings == before.warnings
    served = composition.served - {_LEVER}
    assert DISPATCH.preconditions(table.paths(), composition) == DISPATCH.preconditions(
        before.paths(), _without_lever(composition)
    )
    assert served == _without_lever(composition).served


def test_the_default_off_switch_keeps_it_off():
    table = _table(F11, 16, knobs={LEVERS.DEFAULT_KNOB: "off"})
    assert not table.on(_LEVER) and table.decisions[_LEVER].source == "stock"


# --------------------------------------------------------------------------
# On: exactly the lever
# --------------------------------------------------------------------------
@pytest.mark.parametrize("point", sorted(F11_POINT_SWITCHES))
@pytest.mark.parametrize("arena", ["dense", "windowed"])
@pytest.mark.parametrize("mbs", [1, 4, 8, 16])
def test_on_adds_exactly_the_lever(point, arena, mbs):
    _, composition = _compositions(DISPATCH, **F11_POINT_SWITCHES[point])
    table = _table(composition, mbs, arena, knobs={KNOB: "on"})
    before = _table(_without_lever(composition), mbs, arena)
    assert table.on(_LEVER) and table.decisions[_LEVER].source == "knob"
    assert table.paths() == before.paths() | {_LEVER}
    assert not table.warnings or table.warnings == before.warnings


def test_on_needs_the_draft_head():
    with pytest.raises(ValueError, match=KNOB + "=on, but it builds on draft_head"):
        _table(F11, 16, knobs={KNOB: "on", LEVERS.knob_name("draft_head"): "off"})


def test_on_where_the_composition_does_not_serve_it_raises(monkeypatch):
    monkeypatch.delenv(_F11_ENV)
    for sm, tp in ((103, 8), (107, 8), (107, 4), (103, 4)):
        with pytest.raises(ValueError, match="does not serve " + _LEVER):
            DISPATCH.table_for(TARGET_PATHS, sm, tp, 16, "gen", "windowed", {KNOB: "on"})


def test_under_the_default_off_switch_its_knob_still_turns_it_on():
    table = _table(F11, 4, knobs={LEVERS.DEFAULT_KNOB: "off", KNOB: "on"})
    assert table.on(_LEVER) and table.on("draft_head")


# --------------------------------------------------------------------------
# The install point
# --------------------------------------------------------------------------
class _Recorder:
    def __init__(self) -> None:
        self.calls: list = []

    def fn(self, name, result=True):
        def call(*args, **kwargs):
            self.calls.append(name)
            return result

        return call


def _install_stubs(recorder: _Recorder) -> dict:
    """Stub modules for every module ``adopt_drafter`` imports, each recording its install."""
    head = types.SimpleNamespace(multimem=None, multimem_refusal=None)
    leaves = {
        "kernels.drafter_block_decode.block_decode": {"install": "drafter_block_decode"},
        "kernels.wide_drafter_window_attention.attention": {
            "install": "wide_drafter_window_attention"
        },
        "kernels.draft_head.head": {
            "install": "draft_head",
            "install_sampled": "draft_head_sampled",
        },
        "kernels.wide_draft_topk.exchange": {"install": "wide_draft_topk"},
        "spec_worker": {"install": "spec_worker"},
        "kernels.context_kv_fork.fork": {"install": "context_kv_fork"},
        "kernels.verify_fold.fold": {"install": "verify_fold"},
        "kernels.drafter_hops.hops": {
            "install": "drafter_hops",
            "install_wide": "wide_drafter_hops",
        },
        "kernels.drafter_pdl_chain.chain": {"install": "drafter_pdl_chain"},
        "kernels.split_sampler.target_head": {
            "install": ("split_sampler", head),
            "widen": "wide_split_sampler",
        },
        "kernels.drafter_window_compact.compact": {"install": "drafter_window_compact"},
    }
    modules = {}
    for dotted, functions in leaves.items():
        parts = dotted.split(".")
        for i in range(1, len(parts)):
            name = f"{_PACKAGE}." + ".".join(parts[:i])
            if name not in modules:
                package = types.ModuleType(name)
                package.__path__ = []
                modules[name] = package
        leaf = types.ModuleType(f"{_PACKAGE}.{dotted}")
        for function, spec in functions.items():
            label, result = spec if isinstance(spec, tuple) else (spec, True)
            setattr(leaf, function, recorder.fn(label, result))
        modules[leaf.__name__] = leaf
    for name, module in modules.items():
        parent, _, child = name.rpartition(".")
        if parent in modules:
            setattr(modules[parent], child, module)
    return modules


class _Plan:
    """What ``adopt_drafter`` asks of a plan: the table's paths and its parameters."""

    def __init__(self, table) -> None:
        self.table = table

    def enabled(self, name: str) -> bool:
        assert name in DISPATCH.FAST_PATH_NAMES, name
        return self.table.on(name) if name in self.table.decisions else False

    def param(self, name: str, key: str):
        return self.table.param(name, key)

    def installed(self, *args, **kwargs) -> None:
        pass

    def declined(self, *args, **kwargs) -> None:
        pass


def _adopt(monkeypatch, table) -> list:
    recorder = _Recorder()
    for name, module in _install_stubs(recorder).items():
        monkeypatch.setitem(sys.modules, name, module)
    llm = types.SimpleNamespace(spec_worker=object(), draft_model=object(), model=object())
    shell = types.SimpleNamespace(llm=llm, _mapping=object())
    DRAFTER.adopt_drafter(shell, _Plan(table))
    return recorder.calls


@pytest.mark.parametrize("point", sorted(F11_POINT_SWITCHES))
@pytest.mark.parametrize("mbs", [1, 4, 16])
def test_the_install_follows_the_draft_head_and_precedes_the_worker_classes(
    point, mbs, monkeypatch
):
    _, composition = _compositions(DISPATCH, **F11_POINT_SWITCHES[point])
    off = _adopt(monkeypatch, _table(composition, mbs, "dense"))
    on = _adopt(monkeypatch, _table(composition, mbs, "dense", knobs={KNOB: "on"}))
    assert _LEVER not in off
    assert [call for call in on if call != _LEVER] == off
    before = [c for c in ("draft_head", "wide_draft_topk") if c in on]
    position = on.index(_LEVER)
    assert on[position - len(before) : position] == before
    assert on[position + 1] == "spec_worker"


# --------------------------------------------------------------------------
# The CUDA source
# --------------------------------------------------------------------------
def _sources() -> tuple:
    tree = ast.parse((_TARGET / "ops/spec/head_sampler.py").read_text())
    for node in tree.body:
        if _assigned(node) == ["SOURCES"]:
            return ast.literal_eval(node.value)
    raise AssertionError("head_sampler.SOURCES not found")


def test_the_sampled_walk_is_in_the_head_sampler_library():
    assert "draft_path_sample.cuh" in _sources()
    source_dir = _TARGET / "ops/spec/_head_sampler"
    assert (source_dir / "draft_path_sample.cuh").is_file()
    cu = (source_dir / "head_sampler.cu").read_text()
    assert '#include "draft_path_sample.cuh"' in cu
    assert re.search(r'm\.def\(\s*"draft_path_sample\(', cu)
    assert 'm.impl("draft_path_sample", &draftPathSample);' in cu
    assert cu.count("TORCH_LIBRARY(musespark_open_head_sampler, m)") == 1
