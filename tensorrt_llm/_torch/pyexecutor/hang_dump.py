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
"""Self-diagnosing executor hangs (HANG_DUMP_ENV, default off; ctx and gen executors alike).

A thread of its own reads how long the executor's HangDetector has gone without a checkpoint (lock-free; None while it
is disarmed, e.g. while the loop waits for requests). Past HANG_DUMP_ENV seconds it writes, once per stall and before
anything aborts (the HangDetector's timeout, a MoE dispatch kernel's own timeout some 4 minutes into a stall):
  * every thread's Python stack (faulthandler, which takes no lock);
  * each registered provider's state (the landing gate's tickets, the loaders' last steps, queried streams and
    events), each run on a helper thread with a deadline: a provider stuck on a lock or in the CUDA driver costs its
    deadline and is reported stuck, which is itself the finding;
  * with HANG_DUMP_PYSPY_ENV naming a py-spy binary, `py-spy dump --native` of this process: every thread's native
    frames, i.e. where in the driver or a library each one waits. The process allows the attach up front (prctl
    PR_SET_PTRACER, needed under Yama ptrace_scope 1, where only ancestors may attach).
All of it goes to stderr through os.write, not through the logger, whose queue may be what is stuck. `dump` also runs
synchronously on demand, e.g. right before a deliberate abort.
"""

import faulthandler
import os
import subprocess
import sys
import threading
import time
from typing import Callable, List, Optional, Tuple

#: Seconds without an executor iteration before the dump (unset or 0: off). Keep it below the HangDetector timeout
#: and below the MoE dispatch timeout, so the dump comes while the hang is still in place.
HANG_DUMP_ENV = "TLLM_HANG_DUMP_S"
#: Path to a py-spy binary for the native stacks (optional).
HANG_DUMP_PYSPY_ENV = "TLLM_HANG_DUMP_PYSPY"
PROVIDER_DEADLINE_S = 5.0
PYSPY_DEADLINE_S = 90.0
_PR_SET_PTRACER = 0x59616D61
_PR_SET_PTRACER_ANY = 0xFFFFFFFFFFFFFFFF


def _write(text: str) -> None:
    data = text.encode(errors="replace")
    try:
        while data:
            data = data[os.write(2, data):]
    except OSError:
        pass


def allow_ptrace() -> bool:
    """Let any process of this user attach to this one (Yama ptrace_scope 1 otherwise allows only ancestors)."""
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        return libc.prctl(_PR_SET_PTRACER, ctypes.c_ulong(_PR_SET_PTRACER_ANY), 0, 0, 0) == 0
    except Exception:  # noqa: BLE001 - best effort; py-spy then reports the refusal itself
        return False


#: Set to 1 to let a profiler of this user attach to the serving process (trtllm-serve's HTTP server, which builds no
#: executor and so no HangDump) under Yama ptrace_scope 1. Default off; HANG_DUMP_PYSPY_ENV set also turns it on.
SERVE_ALLOW_PTRACE_ENV = "TLLM_SERVE_ALLOW_PTRACE"


def allow_ptrace_if_enabled(environ: Optional[dict] = None) -> Optional[bool]:
    """The serving process's counterpart of HangDump's prctl: only when SERVE_ALLOW_PTRACE_ENV is 1 or
    HANG_DUMP_PYSPY_ENV names a py-spy, call allow_ptrace() once. None when off (nothing called), else its result.
    Under scope 1 an outside py-spy of the same user is refused without it (measured 11-24: 2224769, Permission
    Denied without the prctl, attached with it)."""
    env = os.environ if environ is None else environ
    if env.get(SERVE_ALLOW_PTRACE_ENV, "0").strip() != "1" and not env.get(HANG_DUMP_PYSPY_ENV):
        return None
    return allow_ptrace()


def run_with_deadline(fn: Callable[[], object], deadline_s: float) -> Tuple[bool, str]:
    """`fn()` on a helper thread: (True, its text) when it returned within `deadline_s`, else (False, why)."""
    box: List[str] = []

    def target():
        try:
            box.append(str(fn()))
        except BaseException as exc:  # noqa: BLE001 - reported
            box.append(f"raised {type(exc).__name__}: {exc}")

    thread = threading.Thread(target=target, daemon=True, name="hang-dump-provider")
    thread.start()
    thread.join(deadline_s)
    if thread.is_alive():
        return False, f"still running after {deadline_s:g} s (waiting on a lock or in the CUDA driver)"
    return True, box[0] if box else ""


class HangDump:
    """One per executor; see the module docstring."""

    def __init__(self, rank: int, after_s: float, idle_s: Callable[[], Optional[float]], pyspy: Optional[str] = None,
                 clock: Callable[[], float] = time.monotonic, start: bool = True):
        """`idle_s()`: seconds since the executor's last checkpoint, None while there is nothing to watch."""
        self.rank = rank
        self.after_s = float(after_s)
        self.pyspy = pyspy
        self._idle_s = idle_s
        self._clock = clock
        self._providers: List[Tuple[str, Callable[[], object]]] = []
        self._dumped_for: Optional[float] = None
        self.dumps = 0
        self._stop = threading.Event()
        self.ptrace_allowed = allow_ptrace() if pyspy else False
        self._thread: Optional[threading.Thread] = None
        if start:
            self._thread = threading.Thread(target=self._watch, daemon=True, name=f"hang-dump-{rank}")
            self._thread.start()

    def add_provider(self, name: str, fn: Callable[[], object]) -> None:
        """`fn()` returns the text a dump prints under `name`; it may block (it gets a deadline)."""
        self._providers.append((name, fn))

    def check(self) -> bool:
        """One look at the executor; dumps once per stall. True when it dumped (the watch thread's step)."""
        idle = self._idle_s()
        if idle is None or idle < self.after_s:
            return False
        since = round(self._clock() - idle, 1)  # the stalled checkpoint: one dump per stall
        if self._dumped_for == since:
            return False
        self._dumped_for = since
        self.dump(f"no executor checkpoint for {idle:.0f} s")
        return True

    def _watch(self) -> None:
        tick = max(0.05, min(self.after_s / 4.0, 5.0))
        while not self._stop.wait(tick):
            self.check()

    def dump(self, reason: str) -> None:
        _write(f"\n==== HANG DUMP rank {self.rank} pid {os.getpid()} at {time.strftime('%Y-%m-%d %H:%M:%S')}: "
               f"{reason} ====\n")
        try:
            faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
        except Exception as exc:  # noqa: BLE001
            _write(f"faulthandler failed: {exc}\n")
        for name, fn in list(self._providers):
            ok, text = run_with_deadline(fn, PROVIDER_DEADLINE_S)
            _write(f"---- {name}{'' if ok else ' (STUCK)'} ----\n{text}\n")
        if self.pyspy:
            _write(self._pyspy_dump())
        _write(f"==== END HANG DUMP rank {self.rank} ====\n")
        self.dumps += 1

    def _pyspy_dump(self) -> str:
        """`py-spy dump --native`; where native unwinding is not supported (py-spy on aarch64) the same without it --
        every thread's Python frames, read from outside the process."""
        if not os.path.exists(self.pyspy):
            return f"---- py-spy: {self.pyspy} not found ----\n"
        text = ""
        for flags in (["--native"], []):
            label = " ".join(["py-spy dump"] + flags)
            try:
                out = subprocess.run([self.pyspy, "dump", *flags, "--pid", str(os.getpid())],
                                     capture_output=True, text=True, timeout=PYSPY_DEADLINE_S)
            except subprocess.TimeoutExpired:
                return text + f"---- {label}: no answer in {PYSPY_DEADLINE_S:g} s ----\n"
            except Exception as exc:  # noqa: BLE001
                return text + f"---- {label} failed: {type(exc).__name__}: {exc} ----\n"
            text += (f"---- {label} (rc {out.returncode}, attach allowed {self.ptrace_allowed}) ----\n"
                     f"{out.stdout}{out.stderr}\n")
            if out.returncode == 0 or "not supported" not in (out.stdout + out.stderr):
                return text
        return text

    def stop(self) -> None:
        self._stop.set()


def from_env(rank: int, idle_s: Callable[[], Optional[float]]) -> Optional[HangDump]:
    """The executor's dump thread when HANG_DUMP_ENV > 0, else None."""
    after = float(os.environ.get(HANG_DUMP_ENV, "0") or 0)
    if after <= 0:
        return None
    return HangDump(rank, after, idle_s, pyspy=os.environ.get(HANG_DUMP_PYSPY_ENV) or None)
