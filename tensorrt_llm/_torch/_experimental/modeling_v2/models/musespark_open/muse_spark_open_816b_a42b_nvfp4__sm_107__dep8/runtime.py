# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The executor hooks the shell declares (``tensorrt_llm/_torch/pyexecutor/runtime_hooks.py``).

The executor reads a model's hooks through ``runtime_hooks_of``; the shell's
``runtime_hooks`` property returns what ``make_runtime_hooks`` built, or None, which
the executor reads as the all-off default. ``make_runtime_hooks`` builds the hooks of
the plan's executor-hook fast paths (``EXECUTOR_INSTALLERS``, each contributing
``RuntimeHooks`` fields) and returns None when the plan has none.

No executor fast path exists yet, so ``EXECUTOR_INSTALLERS`` is empty and the shell
declares no hooks: the executor runs its built-in step loop.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

from . import dispatch as _dispatch

#: ``(fast path, build(shell, plan) -> {RuntimeHooks field: value})`` for every fast path the
#: ``executor`` hook installs, in the order their fields are merged.
EXECUTOR_INSTALLERS: Tuple[Tuple[str, Callable[[Any, "_dispatch.Plan"], Dict[str, Any]]], ...] = ()


def executor_paths(plan: "_dispatch.Plan"):
    """The plan's fast paths that the executor hooks install."""
    return _dispatch.hook_paths(plan.paths, "executor")


def make_runtime_hooks(shell: Any, plan: "_dispatch.Plan") -> Optional[Any]:
    """The ``RuntimeHooks`` of the plan's executor fast paths, or None when it has none.

    Raises:
        ValueError: if the plan carries an executor fast path without an installer, or
            two installers set the same ``RuntimeHooks`` field.
    """
    if not executor_paths(plan):
        return None
    missing = _dispatch.uninstallable(plan.paths, "executor", EXECUTOR_INSTALLERS)
    if missing:
        raise ValueError(f"{_dispatch.TAG} dep8: no executor installer for {missing}")
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks

    fields: Dict[str, Any] = {}
    for name, build in EXECUTOR_INSTALLERS:
        if not plan.enabled(name):
            continue
        for field, value in build(shell, plan).items():
            if field in fields:
                raise ValueError(f"{_dispatch.TAG} dep8: {name} sets RuntimeHooks.{field} twice")
            fields[field] = value
    return RuntimeHooks(**fields)
