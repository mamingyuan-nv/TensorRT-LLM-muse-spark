# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import collections
import logging
import os
import re
import sys
import threading
import time
from collections.abc import Mapping
from typing import Dict, Optional

try:
    from polygraphy.logger import G_LOGGER
except ImportError:
    G_LOGGER = None

# Numeric ordering for severity comparison.  Lower value = more verbose.
_SEVERITY_NUMERIC = {
    "trace": 0,
    "debug": 10,
    "verbose": 10,
    "info": 20,
    "warning": 30,
    "error": 40,
    "internal_error": 50,
}

# Map severity tag constants (e.g. "[I]") to level names used in _SEVERITY_NUMERIC.
_TAG_TO_LEVEL_NAME = {
    "[F]": "internal_error",
    "[E]": "error",
    "[W]": "warning",
    "[I]": "info",
    "[V]": "verbose",
    "[D]": "debug",
}


def _extract_module(qualname: str) -> str:
    """Extract the first sub-package after ``tensorrt_llm`` from a dotted module name.

    Examples:
        ``tensorrt_llm.runtime.generation``    -> ``runtime``
        ``tensorrt_llm._torch.pyexecutor.foo`` -> ``_torch``
        ``tensorrt_llm.logger``                -> ``logger``
        ``__main__``                           -> ``""``
    """
    parts = qualname.split(".")
    # Find the last occurrence of "tensorrt_llm" (mirrors the C++ rfind approach).
    idx = -1
    for i, p in enumerate(parts):
        if p == "tensorrt_llm":
            idx = i
    if idx >= 0 and idx + 1 < len(parts):
        return parts[idx + 1]
    return ""


_MODULE_WIDTH = 8

# Abbreviation table for module names exceeding _MODULE_WIDTH characters.
_MODULE_ABBREVIATIONS = {
    "auto_parallel": "autoprll",
    "deep_gemm": "deepgemm",
    "flash_mla": "flashmla",
    "quantization": "quantize",
    "scaffolding": "scaffold",
    "visual_gen": "vis_gen",
    "__pycache__": "pycache",
    "tokenizer": "tokenizr",
}


def _format_module(name: str) -> str:
    """Return a display string for *name*.

    Long names are abbreviated via ``_MODULE_ABBREVIATIONS``; no padding is
    applied, so short names print at their natural width.
    """
    display = _MODULE_ABBREVIATIONS.get(name, name)
    return display[:_MODULE_WIDTH]


# Cache: filename -> module name (avoids repeated frame inspection).
_filename_to_module: Dict[str, str] = {}


def _get_caller_module() -> str:
    """Walk the call stack to find the first frame outside logger.py and return its module."""
    frame = sys._getframe(1)
    logger_file = __file__
    while frame is not None:
        if frame.f_code.co_filename != logger_file:
            break
        frame = frame.f_back
    if frame is None:
        return ""
    filename = frame.f_code.co_filename
    # Only cache real file paths (not <string>, <stdin>, etc.)
    if not filename.startswith("<"):
        cached = _filename_to_module.get(filename)
        if cached is not None:
            return cached
    module = _extract_module(frame.f_globals.get("__name__", ""))
    if not filename.startswith("<"):
        _filename_to_module[filename] = module
    return module


def _parse_module_levels(env_value: str) -> Dict[str, int]:
    """Parse ``TLLM_LOG_LEVEL_BY_MODULE`` env-var value.

    Format: ``"level:mod1,mod2;level:mod3,mod4"``
    Example: ``"debug:runtime,_torch;info:serve;warning:executor"``

    Returns a dict mapping module name -> numeric severity threshold.
    """
    result: Dict[str, int] = {}
    for group in env_value.split(";"):
        group = group.strip()
        if not group:
            continue
        if ":" not in group:
            print(
                f'[TRT-LLM][WARNING] TLLM_LOG_LEVEL_BY_MODULE: skipping malformed group "{group}"',
                file=sys.stderr,
            )
            continue
        level_str, _, module_list = group.partition(":")
        level_str = level_str.strip().lower()
        numeric = _SEVERITY_NUMERIC.get(level_str)
        if numeric is None:
            print(
                f'[TRT-LLM][WARNING] TLLM_LOG_LEVEL_BY_MODULE: unknown level "{level_str}"',
                file=sys.stderr,
            )
            continue
        for mod in module_list.split(","):
            mod = mod.strip()
            if mod:
                result[mod] = numeric
    return result


#: ``TLLM_LOG_ASYNC=1`` (default off): the TRT-LLM logger's records are written by one background thread, so a log
#: call never waits on a slow stdout. Why: in oci-jhb GL1 (job 2050722) the Slurm stdout forwarding of two gen nodes
#: fell minutes behind; once a rank's output buffer was full, writing its per-iteration log line blocked for seconds, and
#: because attention-DP ranks meet in a host collective every step, all 16 gen ranks stopped with it (245 stalls over
#: 1 s, 943 s of a 3,600 s window). With the switch on, such a rank keeps stepping and its lines arrive late instead.
ASYNC_ENV_VARIABLE = "TLLM_LOG_ASYNC"
#: Most queued text (in MiB of characters) before INFO-and-below records are dropped (counted, then reported).
ASYNC_MAX_MB_ENV_VARIABLE = "TLLM_LOG_ASYNC_MAX_MB"
DEFAULT_ASYNC_MAX_MB = 256
_LOG_FORMAT = "[%(asctime)s] %(message)s"
_LOG_DATEFMT = "%m/%d/%Y-%H:%M:%S"


class _AsyncStreamHandler(logging.Handler):
    """A stream handler whose writes happen on a background thread (``TLLM_LOG_ASYNC=1``).

    ``emit`` formats the record on the calling thread -- so the time stamp is the call time, exactly as with
    ``logging.StreamHandler`` -- and appends the text to a queue; one daemon thread writes the queued text to the
    stream in arrival order, one ``write`` + ``flush`` per batch. A log call therefore never waits on the stream.

    * While the stream is behind by more than ``max_chars`` queued characters, records below ERROR are dropped and
      counted; the count is written as one warning line when the writer catches up. ERROR and above are never dropped,
      and their call waits up to ``error_wait_s`` for the queue to drain, so a crash right after an error usually
      still has its last lines on the stream.
    * ``flush`` waits (bounded) until the queue is written; ``logging.shutdown`` at interpreter exit calls it, then
      ``close``. Lines still queued when a process ends without running ``atexit`` (``os._exit``, a signal) are lost.
    * A forked child gets its own empty queue and writer thread (lines the parent had queued stay the parent's).
    """

    terminator = "\n"

    def __init__(self, stream, max_chars: int = DEFAULT_ASYNC_MAX_MB << 20, error_wait_s: float = 1.0,
                 flush_timeout_s: float = 5.0):
        super().__init__()
        if max_chars <= 0:
            raise ValueError(f"max_chars must be positive, got {max_chars}")
        self.stream = stream
        self.max_chars = int(max_chars)
        self.error_wait_s = float(error_wait_s)
        self.flush_timeout_s = float(flush_timeout_s)
        self._closed = False
        self._reset_queue()
        self._start_writer()
        if hasattr(os, "register_at_fork"):
            os.register_at_fork(after_in_child=self._after_fork_in_child)

    def _reset_queue(self) -> None:
        self._cond = threading.Condition()
        self._lines = collections.deque()
        self._queued_chars = 0  # queued plus being written
        self._dropped = 0
        self._busy = False

    def _start_writer(self) -> None:
        self._thread = threading.Thread(target=self._run, name="tllm-log-writer", daemon=True)
        self._thread.start()

    def _after_fork_in_child(self) -> None:
        self._reset_queue()
        if not self._closed:
            self._start_writer()

    def _write_now(self, text: str) -> None:
        try:
            self.stream.write(text)
            self.stream.flush()
        except Exception:  # like logging.StreamHandler with raiseExceptions off: never raise from logging
            pass

    def emit(self, record: logging.LogRecord) -> None:
        try:
            text = self.format(record) + self.terminator
        except Exception:
            self.handleError(record)
            return
        severe = record.levelno >= logging.ERROR
        with self._cond:
            if self._closed:
                self._write_now(text)
                return
            if not severe and self._queued_chars + len(text) > self.max_chars:
                self._dropped += 1
                return
            self._lines.append(text)
            self._queued_chars += len(text)
            self._cond.notify_all()
        if severe and self.error_wait_s > 0:
            self.flush(self.error_wait_s)

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._lines and not self._closed:
                    self._cond.wait()
                if not self._lines:
                    return
                batch = list(self._lines)
                self._lines.clear()
                chars = sum(len(t) for t in batch)
                dropped, self._dropped = self._dropped, 0
                self._busy = True
            if dropped:
                batch.append(f"[TRT-LLM] [W] {ASYNC_ENV_VARIABLE}: dropped {dropped} log records below ERROR while the "
                             f"output was more than {self.max_chars} queued characters behind\n")
            try:
                self._write_now("".join(batch))
            finally:
                with self._cond:
                    self._queued_chars -= chars
                    self._busy = False
                    self._cond.notify_all()

    def flush(self, timeout: Optional[float] = None) -> None:
        """Wait until every queued line is written, at most ``timeout`` s (default ``flush_timeout_s``)."""
        deadline = time.monotonic() + (self.flush_timeout_s if timeout is None else timeout)
        with self._cond:
            while self._lines or self._busy:
                left = deadline - time.monotonic()
                if left <= 0 or not self._thread.is_alive():
                    return
                self._cond.wait(left)

    def close(self) -> None:
        self.flush()
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)
        super().close()


def _make_stdout_handler(environ=None, stream=None) -> logging.Handler:
    """The TRT-LLM logger's handler: a plain ``logging.StreamHandler`` on stdout, or with ``TLLM_LOG_ASYNC=1`` an
    ``_AsyncStreamHandler`` on it; both with the same formatter."""
    environ = os.environ if environ is None else environ
    stream = sys.stdout if stream is None else stream
    if (environ.get(ASYNC_ENV_VARIABLE, "") or "").strip() == "1":
        raw = (environ.get(ASYNC_MAX_MB_ENV_VARIABLE, "") or "").strip()
        try:
            max_mb = int(raw) if raw else DEFAULT_ASYNC_MAX_MB
        except ValueError as exc:
            raise ValueError(f"{ASYNC_MAX_MB_ENV_VARIABLE} must be a positive integer, got {raw!r}") from exc
        if max_mb <= 0:
            raise ValueError(f"{ASYNC_MAX_MB_ENV_VARIABLE} must be a positive integer, got {raw!r}")
        handler: logging.Handler = _AsyncStreamHandler(stream, max_chars=max_mb << 20)
    else:
        handler = logging.StreamHandler(stream=stream)
    handler.setFormatter(logging.Formatter(fmt=_LOG_FORMAT, datefmt=_LOG_DATEFMT))
    return handler


class Singleton(type):
    _instances = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super(Singleton, cls).__call__(*args, **kwargs)
        return cls._instances[cls]


class Logger(metaclass=Singleton):
    ENV_VARIABLE = "TLLM_LOG_LEVEL"
    PREFIX = "TRT-LLM"
    DEFAULT_LEVEL = "error"

    INTERNAL_ERROR = "[F]"
    ERROR = "[E]"
    WARNING = "[W]"
    INFO = "[I]"
    VERBOSE = "[V]"
    DEBUG = "[D]"

    def __init__(self):
        environ_severity = os.environ.get(self.ENV_VARIABLE)
        self._set_from_env = environ_severity is not None

        self.rank: Optional[int] = None

        min_severity = environ_severity.lower() if self._set_from_env else self.DEFAULT_LEVEL
        invalid_severity = min_severity not in severity_map
        if invalid_severity:
            min_severity = self.DEFAULT_LEVEL

        self._min_severity = min_severity
        self._logger = logging.getLogger(self.PREFIX)
        self._logger.propagate = False
        # A plain stdout StreamHandler; TLLM_LOG_ASYNC=1 writes from a background thread (see _AsyncStreamHandler).
        self._logger.addHandler(_make_stdout_handler())

        # Parse per-module log level overrides.
        self._module_levels: Dict[str, int] = {}
        module_env = os.environ.get("TLLM_LOG_LEVEL_BY_MODULE")
        if module_env:
            self._module_levels = _parse_module_levels(module_env)

        # Set the underlying Python logger to the minimum of all configured
        # levels so that per-module overrides more verbose than the global
        # level are not silently dropped by Python's logging framework.
        global_py_level = severity_map[min_severity][0]
        if self._module_levels:
            # Map our numeric levels to Python logging levels.
            _numeric_to_py = {
                0: logging.DEBUG,
                10: logging.DEBUG,
                20: logging.INFO,
                30: logging.WARNING,
                40: logging.ERROR,
                50: logging.CRITICAL,
            }
            min_module_py = min(
                _numeric_to_py.get(v, logging.DEBUG) for v in self._module_levels.values()
            )
            self._logger.setLevel(min(global_py_level, min_module_py))
        else:
            self._logger.setLevel(global_py_level)

        self._polygraphy_logger = G_LOGGER
        if self._polygraphy_logger is not None:
            self._polygraphy_logger.module_severity = severity_map[min_severity][1]

        # For log_once
        self._appeared_keys = set()

        if invalid_severity:
            self.warning(
                f"Requested log level {environ_severity} is invalid. Using '{self.DEFAULT_LEVEL}' instead"
            )

    @property
    def _global_numeric_level(self) -> int:
        return _SEVERITY_NUMERIC.get(self._min_severity, 0)

    def is_severity_enabled(self, severity_tag: str, module: str = "") -> bool:
        """Check whether a message with *severity_tag* should be emitted.

        If *module* is non-empty and has a per-module override, that takes
        precedence over the global level.
        """
        msg_level = _SEVERITY_NUMERIC.get(_TAG_TO_LEVEL_NAME.get(severity_tag, ""), 0)
        if module and self._module_levels:
            mod_threshold = self._module_levels.get(module)
            if mod_threshold is not None:
                return msg_level >= mod_threshold
        return msg_level >= self._global_numeric_level

    def set_rank(self, rank: int):
        self.rank = rank

    def _func_wrapper(self, severity):
        if severity == self.INTERNAL_ERROR:
            return self._logger.critical
        elif severity == self.ERROR:
            return self._logger.error
        elif severity == self.WARNING:
            return self._logger.warning
        elif severity == self.INFO:
            return self._logger.info
        elif severity == self.VERBOSE or severity == self.DEBUG:
            return self._logger.debug
        else:
            raise AttributeError(f"No such severity: {severity}")

    # A %-conversion specifier (not an escaped %%): %s, %d, %.3f, %(name)s...
    _PERCENT_SPEC = re.compile(
        r"%(?!%)(\([^)]*\))?[-+ #0]*(\d+|\*)?(\.(\d+|\*))?[hlL]?[diouxXeEfFgGcrsa]"
    )

    @classmethod
    def _percent_format(cls, msg) -> Optional[str]:
        """printf-style support: the formatted message, or None to space-join.

        Call sites are widely written in the stdlib-logging style
        ``logger.warning("fell back to %s", choice)``; joining used to print
        the format string literally with the argument appended.  Mirror the
        stdlib rules: a lone Mapping argument feeds ``%(name)s`` fields,
        otherwise the argument tuple is applied.  A message whose arguments do
        not match its specifiers falls back to the historical join rather
        than raising from inside a log call.
        """
        if len(msg) < 2 or not isinstance(msg[0], str):
            return None
        if cls._PERCENT_SPEC.search(msg[0]) is None:
            return None
        args = msg[1:]
        if len(args) == 1 and isinstance(args[0], Mapping):
            args = args[0]
        try:
            return msg[0] % args
        except (TypeError, ValueError, KeyError):
            return None

    def log(self, severity, *msg):
        module = _get_caller_module()
        if not self.is_severity_enabled(severity, module):
            return
        parts = [f"[{self.PREFIX}]"]
        parts.append(severity)
        module_rank = ""
        if module:
            module_rank += f"[{_format_module(module)}]"
        if self.rank is not None:
            module_rank += f"[RANK {self.rank}]"
        if module_rank:
            parts.append(module_rank)
        formatted = self._percent_format(msg)
        if formatted is not None:
            parts.append(formatted)
        else:
            parts.extend(map(str, msg))
        self._func_wrapper(severity)(" ".join(parts))

    def log_once(self, severity, *msg, key):
        assert key is not None, "key is required for log_once"
        if key not in self._appeared_keys:
            self._appeared_keys.add(key)
            self.log(severity, *msg)

    def critical(self, *msg):
        self.log(self.INTERNAL_ERROR, *msg)

    def critical_once(self, *msg, key):
        self.log_once(self.INTERNAL_ERROR, *msg, key=key)

    fatal = critical
    fatal_once = critical_once

    def error(self, *msg):
        self.log(self.ERROR, *msg)

    def error_once(self, *msg, key):
        self.log_once(self.ERROR, *msg, key=key)

    def warning(self, *msg):
        self.log(self.WARNING, *msg)

    def warning_once(self, *msg, key):
        self.log_once(self.WARNING, *msg, key=key)

    def info(self, *msg):
        self.log(self.INFO, *msg)

    def info_once(self, *msg, key):
        self.log_once(self.INFO, *msg, key=key)

    def debug(self, *msg):
        self.log(self.VERBOSE, *msg)

    def debug_once(self, *msg, key):
        self.log_once(self.VERBOSE, *msg, key=key)

    def is_debug_enabled(self) -> bool:
        """Whether a ``debug()`` call from the caller's module would be emitted.

        Guards debug messages whose *arguments* are expensive to build, so that
        the guard and the emission agree on one predicate. Comparing
        ``logger.level`` against the literal ``"debug"`` does not: ``verbose``
        and ``trace`` are at least as verbose, and a per-module
        ``TLLM_LOG_LEVEL_BY_MODULE`` override can enable or disable the
        caller's module independently of the global level.
        """
        return self.is_severity_enabled(self.VERBOSE, _get_caller_module())

    @property
    def level(self) -> str:
        return self._min_severity

    def set_level(self, min_severity):
        if self._set_from_env:
            self.warning(
                f"Logger level already set from environment. Discard new verbosity: {min_severity}"
            )
            return
        self._min_severity = min_severity
        self._logger.setLevel(severity_map[min_severity][0])
        if self._polygraphy_logger is not None:
            self._polygraphy_logger.module_severity = severity_map[min_severity][1]


severity_map = {
    # [0] Python logging level; [1] polygraphy level (appended below when
    # polygraphy is installed).
    "internal_error": [logging.CRITICAL],
    "error": [logging.ERROR],
    "warning": [logging.WARNING],
    "info": [logging.INFO],
    "verbose": [logging.DEBUG],
    "debug": [logging.DEBUG],
    "trace": [logging.DEBUG],
}

if G_LOGGER is not None:
    g_logger_severity_map = {
        "internal_error": G_LOGGER.CRITICAL,
        "error": G_LOGGER.ERROR,
        "warning": G_LOGGER.WARNING,
        "info": G_LOGGER.INFO,
        "verbose": G_LOGGER.SUPER_VERBOSE,
        "debug": G_LOGGER.SUPER_VERBOSE,
        "trace": G_LOGGER.SUPER_VERBOSE,
    }
    for key, value in g_logger_severity_map.items():
        severity_map[key].append(value)

logger = Logger()


def set_level(min_severity):
    logger.set_level(min_severity)
