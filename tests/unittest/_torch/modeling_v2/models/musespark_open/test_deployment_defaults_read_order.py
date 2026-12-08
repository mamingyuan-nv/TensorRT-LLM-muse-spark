# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No deployment-default switch is read before the deployment defaults are applied.

``deployment_defaults.apply`` runs while ``PyTorchModelEngine`` builds the model (``modeling_v2_resolve``). A switch
read earlier in ``_create_py_executor``, or in a constructor called there (``DwdpManager.__init__``), keeps its unset
value and the profile's value is silently ignored (``TRTLLM_DWDP_JIT_FORM_LAYERS`` was). The import-order guard in
``deployment_defaults`` only covers reads at module import; this scan covers the start-up code before the model.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

_REPO = next(p for p in Path(__file__).resolve().parents if (p / "tensorrt_llm" / "_torch").is_dir())
_TORCH = _REPO / "tensorrt_llm" / "_torch"
_DEFAULTS = _TORCH / "_experimental/modeling_v2/models/musespark_open/deployment_defaults.py"
_KEY = re.compile(r"^(MUSESPARK_OPEN|TRTLLM|TLLM)_[A-Z0-9_]+$")


def _profile_keys() -> set[str]:
    keys = set()
    for node in ast.walk(ast.parse(_DEFAULTS.read_text())):
        if isinstance(node, ast.Dict):
            for k in node.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str) and _KEY.match(k.value):
                    keys.add(k.value)
    return keys


def _env_reads(nodes, consts: dict[str, str], before: int = 1 << 30) -> dict[str, int]:
    """``os.environ.get / os.getenv / os.environ[...]`` keys read in ``nodes`` above line ``before``."""
    reads = {}
    for node in (n for top in nodes for n in ast.walk(top)):
        if getattr(node, "lineno", before) >= before:
            continue
        arg = None
        if isinstance(node, ast.Call) and node.args:
            f = ast.unparse(node.func)
            if f in ("os.environ.get", "os.getenv", "environ.get", "getenv"):
                arg = node.args[0]
        elif isinstance(node, ast.Subscript) and ast.unparse(node.value) in ("os.environ", "environ"):
            arg = node.slice
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            reads[arg.value] = node.lineno
        elif isinstance(arg, ast.Name) and arg.id in consts:
            reads[consts[arg.id]] = node.lineno
    return reads


def _module(path: Path):
    tree = ast.parse(path.read_text())
    consts = {t.id: n.value.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
              and isinstance(n.value.value, str) for t in n.targets if isinstance(t, ast.Name)}
    return tree, consts


def _function(tree, name: str, cls: str | None = None):
    scope = tree.body
    if cls is not None:
        scope = next(n for n in scope if isinstance(n, ast.ClassDef) and n.name == cls).body
    return next(n for n in scope if isinstance(n, ast.FunctionDef) and n.name == name)


def test_no_profile_switch_read_before_the_model_is_built():
    keys = _profile_keys()
    assert "TRTLLM_DWDP_JIT_FORM_LAYERS" in keys and len(keys) > 50

    creator, creator_consts = _module(_TORCH / "pyexecutor/py_executor_creator.py")
    fn = _function(creator, "_create_py_executor")
    model_build = min(n.lineno for n in ast.walk(fn)
                      if isinstance(n, ast.Call) and ast.unparse(n.func) == "PyTorchModelEngine")
    early = {k: f"py_executor_creator.py:{line}" for k, line in _env_reads([fn], creator_consts, model_build).items()}

    dwdp, dwdp_consts = _module(_TORCH / "pyexecutor/dwdp.py")
    init = _function(dwdp, "__init__", cls="DwdpManager")
    early.update({k: f"dwdp.py:{line} (DwdpManager.__init__)" for k, line in _env_reads([init], dwdp_consts).items()})

    late = {k: where for k, where in early.items() if k in keys}
    assert not late, (f"deployment-default switches read before the defaults are applied (their profile value would be "
                      f"ignored): {late}; read them after the model is built, or keep them in the role environment")
