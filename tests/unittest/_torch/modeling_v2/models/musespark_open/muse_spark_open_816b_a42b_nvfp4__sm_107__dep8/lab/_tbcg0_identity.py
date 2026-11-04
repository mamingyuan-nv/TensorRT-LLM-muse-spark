#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T-BCG-0 (DESIGN.md 6.7): the S0 identity of the dep8 target on the real 62-layer model, 2 nodes x 4 GPUs.

Lab harness, not a pytest module (the leading underscore keeps it out of the suites): one MPI rank per GPU, started
by ``run_tbcg0.sbatch`` with the env and engine arguments of the served ``dep8v2s0_gen`` arm (``modeling_v2:
require``, r2 model env, ``MUSESPARK_OPEN_FUSED_PREATTN`` unset) and the tree's ``v2s0`` export mounted over the
installed modeling_v2 package and the two engine files.

What it builds. Every rank calls the engine's own ``create_py_executor`` with those arguments, so the shell
(``ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep8``) is constructed by the loader with the stage's real
``TARGET_PATHS``, the checkpoint is loaded, the KV cache is sized and the engine warms up and captures its decode CUDA
graphs (B = 1..32) and breakable prefill graphs (default buckets), exactly as serving does. The one harness change to
the engine: ``PyExecutor.start_worker`` is wrapped so that the final executor's loop is not started (the KV-capacity
profiling executor, which runs its dummy requests through its loop, starts and stops as in serving); the harness
drives ``model_engine.forward`` itself with hand-built ``ScheduledRequests`` on all 8 ranks.

What it compares. On the same adopted ``Dep8Core`` instance and the same inputs:

* ``d8``      : the served forward -- ``Dep8Core.forward`` (``_select_target`` -> ``DecodeTarget`` / ``PrefillTarget``);
* ``builtin`` : ``MuseSparkOpenModel.forward`` bound to that instance (an instance attribute ``forward``, so the
                engine, the graph runners and the shell call it where they call the core);
* ``d8_rep``  : ``d8`` again (run-to-run determinism; without it a mismatch could not be attributed to the target);
* ``neg_bf16``: ``d8`` with a test-only forward hook on decoder layer ``NEG_LAYER`` that adds 1 ulp to every element of
                row 0 of the BF16 attention input that layer hands to the next one (bit pattern + 1). (One element
                is not enough everywhere: the next layer quantizes Q/K/V to e4m3, which can absorb a 1-ulp BF16
                change of a single input element -- job 958950, one rank per case.)
* ``neg_fp32``: the same on row 0 of the layer's FP32 residual output.
  The hook is armed only while a negative arm runs (and therefore only in the graphs captured for it).

Per arm and rank it records the core output (the final-norm hidden states, BF16, real rows only), the logits the
engine returns, and per decoder layer an exact fingerprint of its output (int64 sum of the FP32 residual's bit
patterns and of the BF16 hand-over's bit patterns, real rows only). Identity = all three bitwise equal on every rank.

Cases (DESIGN 2.5 (c), 6.7 T-BCG-0; workload: decode 32 req/rank at ~141.6k KV, prefill 5 x 1,600 per rank):

* ``A_graph``  : decode, B = 32 per rank at long KV (140,609 + 64 j tokens, j = 0..31), through the engine's
                 ``CUDAGraphRunner``: per arm the graphs are cleared and B = 32 is captured (warm-up flag and the
                 steady-state MoE all-to-all budget, as the engine's own capture), then replayed for the measurement.
                 ``boot``: before anything is cleared, the graph the engine captured at start-up is replayed (logits
                 only: no harness hook is inside that graph).
* ``A_eager``  : the same step with the decode graphs disabled (``no_cuda_graph``): ``DecodeTarget`` runs eagerly.
* ``B_bcg``    : rank 0 one fresh 1,600-token context, ranks 1..7 the 32 decode rows of A; max 1,600 -> every rank pads
                 to bucket 1,792 and replays the breakable prefill graph (decode ranks run their rows through
                 ``PrefillTarget``). Per arm the graphs are cleared and bucket 1,792 is captured as the engine's
                 ``_capture_prefill_cuda_graphs`` does (its warm-up batch built directly: the engine's capacity probe
                 is defined only on an empty KV manager); ``boot`` replays the start-up graph. Layer fingerprints include
                 the padded rows here (the captured body is bucket-shaped), so they are recorded, not asserted.
* ``C_eager``  : every rank 5 fresh 1,600-token contexts = 8,000 tokens (> 3,072: eager).
* ``Bp_bcg``, ``Cp_eager`` (after the main verdict): B and C with each context over a 139,008-token cached prefix
  (KV history allocated with the engine's history hint, contents random), the r4c step shape.

KV contents: after start-up the engine zeroes the KV pools; the harness fills every pool with seeded random FP8
values (per rank) through the manager's own one-layer-per-pool views, so long-KV attention reads finite, non-trivial
history. Token ids are seeded random per rank.

Path checks: the harness wraps ``CUDAGraphRunner.replay`` and ``BreakableCUDAGraphRunner.execute`` of this engine
with counters, so each case asserts which path ran (decode graph, bucket-1,792 replay, or eager) on every rank.

Watchdog: every phase has a wall-clock deadline; a rank that passes it dumps all thread stacks and exits non-zero --
a hang is a failure. An exception on one rank aborts the MPI job (the others would block in a collective).

Output: ``$TBCG0_OUT/rank<k>.json`` (per rank), ``summary.json`` and ``RESULT`` / ``VERDICT`` lines in rank 0's log.
"""
from __future__ import annotations

import faulthandler
import hashlib
import json
import os
import sys
import threading
import time
import traceback
import types

NEG_LAYER = 30
SEED = 20261103
DECODE_B = 32
DECODE_KV0, DECODE_KV_STEP = 140_609, 64  # kv lengths 140,609 .. 142,593 (mean 141,601)
CTX_NEW = 1_600
CTX_PER_RANK = 5
PREFIX = 139_008
BUCKET = 1_792
WATCHDOG = {"boot": 3600, "kvfill": 900, "step": 900, "final": 300}


# ----------------------------------------------------------------------------------------------- env emission (sbatch)
def emit_env(recipe_path: str, arm_cache: str, job_cache: str) -> None:
    """Print ``export`` lines for the recipe's environment (top level + roles.agg.env), the arm's cache paths
    redirected to this job's cache directory. Run once by the sbatch, before the ranks start."""
    import shlex

    import yaml

    rec = yaml.safe_load(open(recipe_path))
    env = dict(rec.get("environment") or {})
    env.update((rec["roles"]["agg"].get("env") or {}))
    for k, v in sorted(env.items()):
        v = str(v).replace(arm_cache, job_cache)
        print(f"export {k}={shlex.quote(v)}")
    print("unset MUSESPARK_OPEN_FUSED_PREATTN")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--emit-env":
    emit_env(*sys.argv[2:5])
    sys.exit(0)

# ----------------------------------------------------------------------------------------------- multi-rank harness
from mpi4py import MPI  # noqa: E402  (MPI_Init after the env is in place)

W = MPI.COMM_WORLD
RANK, WORLD = W.Get_rank(), W.Get_size()
OUT = os.environ["TBCG0_OUT"]
RECIPE = os.environ["TBCG0_RECIPE"]
MODEL = os.environ.get("TBCG0_MODEL", "/model")
RUN_PREFIX_CASES = os.environ.get("TBCG0_PREFIX_CASES", "1") == "1"
T0 = time.time()


def log(*a):
    print(f"[tbcg0 r{RANK} +{time.time() - T0:7.1f}s]", *a, flush=True)


def log0(*a):
    if RANK == 0:
        log(*a)


class Watchdog:
    """A rank past its phase deadline dumps every thread's stack and exits: a hang is a failure."""

    def __init__(self):
        self.label, self.deadline = None, None
        threading.Thread(target=self._run, daemon=True, name="tbcg0-watchdog").start()

    def arm(self, label, seconds):
        self.label, self.deadline = label, time.monotonic() + seconds

    def _run(self):
        while True:
            time.sleep(2.0)
            d = self.deadline
            if d is not None and time.monotonic() > d:
                msg = f"WATCHDOG rank {RANK}: phase '{self.label}' passed its deadline -> HANG (failure)"
                print(msg, flush=True)
                try:
                    with open(os.path.join(OUT, f"rank{RANK}.watchdog"), "w") as f:
                        f.write(msg + "\n")
                except Exception:
                    pass
                faulthandler.dump_traceback(all_threads=True)
                os._exit(42)


WD = Watchdog()


def agree(ok: bool) -> bool:
    return bool(W.allreduce(int(bool(ok)), op=MPI.MIN))


def sha256_tensor(t) -> str:
    import torch

    t = t.contiguous()
    if t.dtype in (torch.bfloat16, torch.float16):
        t = t.view(torch.int16)
    return hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()


def compare(a, b) -> dict:
    """Bitwise comparison of two CPU tensors, plus the max |a - b| over the finite pairs (float64)."""
    import torch

    out = {"shape": list(a.shape), "dtype": str(a.dtype)}
    if a.shape != b.shape or a.dtype != b.dtype:
        out.update(bitwise=False, note=f"shape/dtype {tuple(a.shape)}/{a.dtype} vs {tuple(b.shape)}/{b.dtype}")
        return out
    if a.numel() == 0:
        out.update(bitwise=True, n_diff=0, numel=0, max_abs_diff=0.0)
        return out
    itype = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    ia, ib = a.contiguous().view(itype), b.contiguous().view(itype)
    n_diff = int((ia != ib).sum())
    if a.is_floating_point():
        fa, fb = a.double(), b.double()
        fin = torch.isfinite(fa) & torch.isfinite(fb)
        d = (fa - fb).abs()[fin]
        max_abs = float(d.max()) if d.numel() else 0.0
        nonfinite = [int((~torch.isfinite(fa)).sum()), int((~torch.isfinite(fb)).sum())]
    else:
        max_abs = float((a.double() - b.double()).abs().max())
        nonfinite = [0, 0]
    out.update(bitwise=n_diff == 0, n_diff=n_diff, numel=a.numel(), max_abs_diff=max_abs, nonfinite=nonfinite)
    if n_diff:
        first = int((ia != ib).flatten().nonzero()[0])
        out["first_diff_flat_index"] = first
    return out


def _main() -> None:
    WD.arm("boot", WATCHDOG["boot"])
    import torch

    device_id = RANK % torch.cuda.device_count()  # as the worker (executor/base_worker.py _get_comm_ranks_device_id)
    torch.cuda.set_device(device_id)
    record = {"rank": RANK, "world": WORLD, "host": os.uname().nodename, "cases": {}, "env": {}}
    for k, v in sorted(os.environ.items()):
        if k.startswith(("MUSESPARK_", "TRTLLM_", "TLLM_", "TRT_LLM_", "NCCL_", "UCX_", "PYTHON", "LD_PRELOAD",
                         "PYTORCH_", "OMPI_", "MPI_", "CUDA_", "SLURM_JOB_ID", "TBCG0_")):
            record["env"][k] = v
    assert "MUSESPARK_OPEN_FUSED_PREATTN" not in os.environ, "DESIGN 5.3: FUSED_PREATTN must be unset"
    assert os.environ.get("PYTHONDONTWRITEBYTECODE") == "1"

    # ---- boot: the engine's own executor creation, without the executor loop ---------------------------------
    import yaml

    from tensorrt_llm._torch.pyexecutor import py_executor as _pxm

    _orig_start_worker = _pxm.PyExecutor.start_worker
    start_calls = {"started": 0, "suppressed": 0}

    def _harness_start_worker(self):
        """Test-only. The KV-capacity profiling executor runs its dummy requests through its own loop
        (``KvCacheCreator.configure_kv_cache_capacity`` sets ``is_warmup``, starts the loop, then shuts the executor
        down): that one runs as in serving. Only the final executor's loop is not started, so the harness can drive
        ``model_engine.forward`` itself."""
        if getattr(self, "is_warmup", False):
            start_calls["started"] += 1
            return _orig_start_worker(self)
        start_calls["suppressed"] += 1
        return None

    _pxm.PyExecutor.start_worker = _harness_start_worker

    from tensorrt_llm._torch.pyexecutor.py_executor_creator import create_py_executor
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
    from tensorrt_llm.llmapi.utils import configure_cpu_affinity

    W.allgather(device_id)
    configure_cpu_affinity(device_id)

    rec = yaml.safe_load(open(RECIPE))
    args = dict(rec["roles"]["agg"]["args"])
    args.pop("perf_metrics_output_dir", None)  # a serving output path; nothing in a forward reads it
    assert args.get("modeling_v2") == "require", args.get("modeling_v2")
    backend = args.pop("backend")
    tp = args.pop("tensor_parallel_size")
    trc = args.pop("trust_remote_code", True)
    llm_args = TorchLlmArgs(model=MODEL, tokenizer=None, trust_remote_code=trc, tensor_parallel_size=tp,
                            backend=backend, **args)
    # The LLM front end's preparation of the args its workers receive (llmapi CachedModelLoader, pytorch backend):
    # the pre-quantized checkpoint's hf_quant_config.json applied to llm_args.quant_config.
    from tensorrt_llm.llmapi.llm_utils import ModelLoader as _FrontEndModelLoader

    record["prequantized"] = bool(_FrontEndModelLoader(llm_args)._update_from_hf_quant_config())
    record["quant_config"] = str(llm_args.quant_config)
    record["llm_args_keys"] = sorted(rec["roles"]["agg"]["args"].keys())
    log0("creating the executor (model load, KV sizing, warm-up, graph capture)")
    tb = time.time()
    ex = create_py_executor(llm_args=llm_args, checkpoint_dir=MODEL, tokenizer=None)
    record["boot_s"] = round(time.time() - tb, 1)
    record["start_worker_calls"] = dict(start_calls)
    record["final_executor_worker_started"] = bool(getattr(ex, "worker_started", None))
    log("executor ready", record["boot_s"], "s; start_worker calls:", start_calls,
        "final executor loop running:", record["final_executor_worker_started"])
    assert not record["final_executor_worker_started"], "the final executor's loop must not run"

    eng = ex.model_engine
    runner = eng._runner
    rm = ex.resource_manager
    mgr = rm.get_resource_manager(runner.kv_cache_manager_key)
    cgr = runner.cuda_graph_runner
    bcg = runner.breakable_cuda_graph_runner
    shell = eng.model
    core = shell.llm.model

    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenModel
    from tensorrt_llm._torch.pyexecutor.engine.runners.common import moe_a2a_steady_state_budget_for_capture
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
    from tensorrt_llm._torch.speculative.utils import resolve_draft_len
    from tensorrt_llm.sampling_params import SamplingParams

    d8_mod = sys.modules[type(shell).__module__]
    import inspect

    d8_file = inspect.getfile(type(shell))
    record["composition"] = {
        "shell": type(shell).__qualname__,
        "shell_module": type(shell).__module__,
        "core": type(core).__qualname__,
        "core_mro1": type(core).__mro__[1].__qualname__,
        "plan_paths": sorted(getattr(shell._plan, "paths", ())),
        "DEP8_PATHS": sorted(getattr(d8_mod, "DEP8_PATHS", ())),
        "target_paths_keys": [list(k) for k in getattr(d8_mod, "TARGET_PATHS", {})],
        "d8_modeling_file": d8_file,
        "d8_modeling_sha256": hashlib.sha256(open(d8_file, "rb").read()).hexdigest(),
        "tree_commit": os.environ.get("TBCG0_TREE_COMMIT", "?"),
        "num_layers": len(core.layers),
        "core_instance_forward_at_boot": repr(core.__dict__.get("forward")),
        "runtime_hooks": repr(getattr(shell, "runtime_hooks", None)),
        "bcg_runner": type(bcg).__name__ if bcg is not None else None,
        "bcg_buckets": sorted(int(n) for n in getattr(bcg, "_graphs", {})) if bcg is not None else [],
        "decode_graph_keys": len(cgr.graphs),
    }
    for f in ("runtime_hooks.py", "py_executor.py"):
        p = os.path.join(os.path.dirname(_pxm.__file__), f)
        record["composition"][f + "_sha256"] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    comp = record["composition"]
    log("composition:", json.dumps(comp))
    assert comp["shell"] == "ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep8", comp["shell"]
    assert comp["core"] == "Dep8Core" and comp["core_mro1"] == "MuseSparkOpenModel", comp
    assert comp["plan_paths"] == comp["DEP8_PATHS"], "the served plan must be the stage's composition"
    assert BUCKET in comp["bcg_buckets"], comp["bcg_buckets"]
    Dep8Core = type(core)
    nl = len(core.layers)
    vocab = int(shell.config.vocab_size)

    # ---- instrumentation: which path ran (graph replay, BCG replay, eager) ---------------------------------------
    path = {"replay": [], "bcg_execute": []}
    _orig_replay = cgr.replay

    def _counting_replay(key, inputs):
        path["replay"].append(int(getattr(key, "batch_size", -1)))
        return _orig_replay(key, inputs)

    cgr.replay = _counting_replay
    _orig_execute = bcg.execute

    def _counting_execute(num_tokens, outer_forward):
        path["bcg_execute"].append(int(num_tokens))
        return _orig_execute(num_tokens, outer_forward)

    bcg.execute = _counting_execute
    targets = {"decode": 0, "prefill": 0}

    def _counting_target(name, fn):
        def wrapped(*a, **k):
            targets[name] += 1
            return fn(*a, **k)
        return wrapped

    core._decode.forward = _counting_target("decode", core._decode.forward)
    core._prefill.forward = _counting_target("prefill", core._prefill.forward)

    # ---- hooks: core output tap, per-layer fingerprints, the negative-control perturbation -----------------------
    hidden = int(shell.config.hidden_size)
    with torch.inference_mode():
        TAP = torch.zeros(8192, hidden, dtype=torch.bfloat16, device="cuda")
        FP = torch.zeros(nl, 2, dtype=torch.int64, device="cuda")
    state = types.SimpleNamespace(perturb=None, fp_rows=None, tap_rows=0)

    def tap_hook(mod, args, out):
        n = out.shape[0]
        TAP[:n].copy_(out)
        state.tap_rows = n

    def neg_hook(mod, args, out):
        if state.perturb is None:
            return None
        hs, nxt = (out if isinstance(out, tuple) else (out, None))
        if state.perturb == "bf16":
            nxt[0].view(torch.int16).add_(1)  # every element of row 0: bit pattern + 1 = 1 ulp
        elif state.perturb == "fp32":
            hs[0].view(torch.int32).add_(1)
        return None

    def make_fp_hook(i):
        def fp_hook(mod, args, out):
            hs, nxt = (out if isinstance(out, tuple) else (out, None))
            n = hs.shape[0] if state.fp_rows is None else min(state.fp_rows, hs.shape[0])
            FP[i, 0].copy_(hs[:n].view(torch.int32).sum(dtype=torch.int64))
            if nxt is not None:
                FP[i, 1].copy_(nxt[:n].view(torch.int16).sum(dtype=torch.int64))
        return fp_hook

    core.register_forward_hook(tap_hook)
    core.layers[NEG_LAYER].register_forward_hook(neg_hook)  # before the fingerprint: it sees the perturbed output
    for i, layer in enumerate(core.layers):
        layer.register_forward_hook(make_fp_hook(i))

    def set_arm(arm: str) -> None:
        inst = core.__dict__.get("forward")
        if inst is not None and getattr(inst, "__func__", None) not in (Dep8Core.forward, MuseSparkOpenModel.forward):
            raise RuntimeError(f"unexpected instance forward on the core: {inst!r}")
        core.__dict__.pop("forward", None)
        state.perturb = {"neg_bf16": "bf16", "neg_fp32": "fp32"}.get(arm)
        if arm == "builtin":
            core.forward = types.MethodType(MuseSparkOpenModel.forward, core)

    def clear_graphs() -> None:
        torch.cuda.synchronize()
        cgr.clear()
        bcg.clear()

    # ---- KV: random finite contents in every pool -----------------------------------------------------------------
    WD.arm("kvfill", WATCHDOG["kvfill"])
    tk = time.time()
    g = torch.Generator(device="cuda")
    g.manual_seed(SEED * 101 + RANK)
    pools = []
    with torch.inference_mode():
        for layer_id, buf in mgr._iter_cache_buffers_for_invalid_check():
            for i in range(0, buf.shape[0], 512):
                sl = buf[i:i + 512]
                r = torch.randn(sl.shape, generator=g, device=sl.device, dtype=torch.float32)
                f8 = r.to(torch.float8_e4m3fn)
                sl.copy_(f8 if sl.dtype == f8.dtype else f8.view(sl.dtype))
            guard = getattr(mgr, "_guard_page_by_layer", {}).get(layer_id)
            if guard is not None and getattr(mgr, "_guard_page_value", None) is not None:
                from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import _fill_kv_pages

                _fill_kv_pages(buf, [guard], mgr._guard_page_value)
            nan_bytes = 0
            for i in range(0, buf.shape[0], 512):
                b8 = buf[i:i + 512].view(torch.uint8)
                nan_bytes += int(((b8 & 0x7F) == 0x7F).sum())  # e4m3fn NaN = S.1111.111
            pools.append({"layer": int(layer_id), "shape": list(buf.shape), "dtype": str(buf.dtype),
                          "guard_page": guard, "e4m3_nan_bytes": nan_bytes})
        torch.cuda.synchronize()
        invalid = bool(mgr.check_invalid_values_in_kv_cache(fill_with_zero=False))
        invalid = invalid or any(p["e4m3_nan_bytes"] for p in pools if p["guard_page"] is None)
    record["kv_fill"] = {"pools": pools, "seconds": round(time.time() - tk, 1), "invalid_after_fill": invalid,
                         "free_blocks": int(mgr.get_num_free_blocks())}
    log("KV filled:", json.dumps(record["kv_fill"]))
    assert agree(not invalid), "NaN/Inf in the KV pools after the random fill"

    # ---- request builders ------------------------------------------------------------------------------------------
    trng = torch.Generator()
    trng.manual_seed(SEED * 7919 + RANK)

    def rand_tokens(n):
        return torch.randint(16, vocab - 16, (n,), generator=trng).tolist()

    def gen_requests(ids, lens):
        reqs = mgr.add_dummy_requests(ids, token_nums=lens, is_gen=True, max_num_draft_tokens=0,
                                      kv_reserve_draft_tokens=runner._config.max_draft_loop_tokens,
                                      use_mrope=runner._config.use_mrope,
                                      max_beam_width=runner._config.max_beam_width)
        if reqs is None:
            return None
        for r, n, t in zip(reqs, lens, rand_tokens(len(reqs))):
            # The dummy's input token (the last of its n tokens, read via get_last_tokens) becomes a random one:
            # drop it (set_generated_tokens keeps the prompt_len = n - 1 history) and add it back with add_new_token,
            # which is what moves the request's last-token record; the length stays n.
            r.set_generated_tokens([[]])
            r.add_new_token(t, 0)
            assert r.get_last_tokens(0) == t and r.max_beam_num_tokens == n, (r.get_last_tokens(0), t,
                                                                              r.max_beam_num_tokens, n)
        return reqs

    def ctx_request(rid, n_new, prefix=0):
        """A context request of n_new random tokens; with prefix > 0 its first ``prefix`` tokens count as cached
        (KV history allocated with the engine's history hint, as a reused prefix; contents = the random fill)."""
        toks = rand_tokens(prefix + n_new)
        req = LlmRequest(request_id=rid, max_new_tokens=1, input_tokens=toks,
                         sampling_config=SamplingParams(n=1, best_of=1, use_beam_search=False)._get_sampling_config(),
                         is_streaming=False)
        if not mgr.prepare_context(req):
            return None
        kv = mgr.kv_cache_map[req.py_request_id]
        kv.stop_committing()  # nothing the harness computes enters the reuse tree
        assert req.context_current_position == 0, req.context_current_position
        if prefix == 0:
            if not mgr.resize_context(req, req.context_chunk_size):
                mgr.free_resources(req)
                return None
        else:
            kv.enable_swa_scratch_reuse = False  # as add_dummy_requests for a non-materialized history
            if not kv.resize(prefix + n_new + mgr.num_extra_kv_tokens, history_length=prefix):
                mgr.free_resources(req)
                return None
            req.set_prepopulated_prompt_len(prefix, mgr.tokens_per_block)
            req.context_chunk_size = n_new
        assert req.context_current_position == prefix and req.context_chunk_size == n_new
        assert req.is_first_context_chunk and req.is_last_context_chunk
        assert req.state == LlmRequestState.CONTEXT_INIT
        return req

    def batch_of(ctx=(), gen=()):
        b = ScheduledRequests()
        b.reset_context_requests(list(ctx))
        b.generation_requests = list(gen)
        resolve_draft_len(runner._config.spec_config, b, max_draft_len=runner._config.max_draft_len,
                          static_draft_len=0, draft_len=0)
        return b

    # ---- one forward of one arm --------------------------------------------------------------------------------------
    def forward(batch, real_rows, *, eager=False):
        state.fp_rows = real_rows if real_rows is not None else None
        n_replay, n_exec = len(path["replay"]), len(path["bcg_execute"])
        torch.cuda.synchronize()
        W.Barrier()
        t = time.time()
        with torch.inference_mode():
            if eager:
                with runner.no_cuda_graph():
                    out = eng.forward(batch, rm)
            else:
                out = eng.forward(batch, rm)
            logits = out["logits"] if isinstance(out, dict) else out
            logits = logits.detach().clone()
            torch.cuda.synchronize()
            ms = (time.time() - t) * 1e3
            tap_rows = state.tap_rows
            hid = TAP[:tap_rows].clone()
            fp = FP.clone()
        return {"logits": logits.cpu(), "hidden_all": hid.cpu(), "fp": fp.cpu(), "ms": round(ms, 2),
                "replays": path["replay"][n_replay:], "bcg_executes": path["bcg_execute"][n_exec:]}

    def capture_decode(batch):
        with eng.set_warmup_flag(), moe_a2a_steady_state_budget_for_capture(), cgr.allow_capture():
            with torch.inference_mode():
                eng.forward(batch, rm)
        torch.cuda.synchronize()

    def warmup_ctx_batch(num_tokens):
        """The batch the engine's ``_create_warmup_request(rm, num_tokens, 0)`` builds for one bucket -- one context
        dummy of ``num_tokens`` tokens (``least_requests``), request id 0 -- without its capacity probes: those call
        ``get_num_free_blocks``, which the KV manager defines only while no request holds a cache, and the case's
        requests are resident here."""
        reqs = mgr.add_dummy_requests([0], token_nums=[num_tokens], is_gen=False,
                                      max_num_draft_tokens=runner._config.max_total_draft_tokens,
                                      kv_reserve_draft_tokens=runner._config.max_draft_loop_tokens,
                                      use_mrope=runner._config.use_mrope, draft_kv_cache_manager=None)
        return None if reqs is None else batch_of(ctx=reqs)

    def capture_bcg(num_tokens):
        """Bucket ``num_tokens`` captured as ``_capture_prefill_cuda_graphs`` does (warm-up flag, steady-state MoE
        all-to-all budget, decode graphs off, a context batch of exactly the bucket on every rank)."""
        with eng.set_warmup_flag(), moe_a2a_steady_state_budget_for_capture(), cgr.allow_capture(), \
                runner.no_cuda_graph(), torch.inference_mode():
            wb = warmup_ctx_batch(num_tokens)
            assert agree(wb is not None), f"no KV room for the {num_tokens}-token BCG capture batch"
            with runner._release_batch_context(wb, rm) as batch:
                runner._assert_all_tp_ranks_have_warmup_batch(batch, num_tokens)
                state.fp_rows = None
                bcg.capture(num_tokens, lambda: runner._forward_warmup(batch, rm, enable_spec_decode=False,
                                                                      runtime_draft_len=0))
        torch.cuda.synchronize()
        assert bcg.has_graph(num_tokens)

    # ---- per-case bookkeeping -----------------------------------------------------------------------------------------
    def summarize(case, arms, real_rows, fp_asserted, expect):
        res = {"real_rows": real_rows, "fp_asserted": fp_asserted, "expect": expect, "arms": {}, "cmp": {}}
        for name, a in arms.items():
            hid = a["hidden_all"][:real_rows] if a["hidden_all"].shape[0] >= real_rows else a["hidden_all"]
            a["hidden"] = hid
            res["arms"][name] = {
                "ms": a["ms"], "replays": a["replays"], "bcg_executes": a["bcg_executes"],
                "target_calls": a.get("targets"),
                "hidden_rows_tapped": int(a["hidden_all"].shape[0]),
                "logits_shape": list(a["logits"].shape),
                "hidden_sha256": sha256_tensor(hid) if name != "boot" or a.get("hidden_valid") else None,
                "logits_sha256": sha256_tensor(a["logits"]),
                "hidden_nonfinite": int((~torch.isfinite(hid.float())).sum()),
                "logits_nonfinite": int((~torch.isfinite(a["logits"])).sum()),
                "hidden_abs_mean": float(hid.float().abs().mean()) if hid.numel() else 0.0,
            }

        def cmp(x, y, what):
            out = {}
            if what in ("hidden", "all"):
                if not (x == "boot" and not arms[x].get("hidden_valid")):
                    out["hidden"] = compare(arms[x]["hidden"], arms[y]["hidden"])
                    if arms[x]["hidden_all"].shape == arms[y]["hidden_all"].shape and \
                            arms[x]["hidden_all"].shape[0] > real_rows:
                        out["hidden_padded_rows_info"] = compare(arms[x]["hidden_all"][real_rows:],
                                                                 arms[y]["hidden_all"][real_rows:])
            out["logits"] = compare(arms[x]["logits"], arms[y]["logits"])
            if x != "boot":
                fpc = (arms[x]["fp"] != arms[y]["fp"])
                out["layer_fp"] = {"equal": not bool(fpc.any()),
                                   "first_layer_diff": int(fpc.any(1).nonzero()[0]) if fpc.any() else None,
                                   "layers_diff": int(fpc.any(1).sum()), "asserted": fp_asserted}
            return out

        if "builtin" in arms:
            for x in ("d8", "d8_rep", "boot", "neg_bf16", "neg_fp32"):
                if x in arms:
                    res["cmp"][f"{x}_vs_builtin"] = cmp(x, "builtin", "all")
        if "d8" in arms and "d8_rep" in arms:
            res["cmp"]["d8_vs_d8_rep"] = cmp("d8", "d8_rep", "all")
        if "boot" in arms and "d8" in arms:
            res["cmp"]["boot_vs_d8"] = cmp("boot", "d8", "all")
        record["cases"][case] = res
        with open(os.path.join(OUT, f"rank{RANK}.json"), "w") as f:
            json.dump(record, f, indent=1, default=str)
        # gather to rank 0 and print one line per comparison
        allres = W.gather(res, root=0)
        if RANK == 0:
            for c in res["cmp"]:
                rows = []
                for r, rr in enumerate(allres):
                    cc = rr["cmp"][c]
                    rows.append({"rank": r,
                                 "hidden": None if "hidden" not in cc else
                                 [cc["hidden"]["bitwise"], cc["hidden"].get("n_diff"), cc["hidden"].get("max_abs_diff")],
                                 "logits": [cc["logits"]["bitwise"], cc["logits"].get("n_diff"),
                                            cc["logits"].get("max_abs_diff")],
                                 "layer_fp": None if "layer_fp" not in cc else
                                 [cc["layer_fp"]["equal"], cc["layer_fp"]["first_layer_diff"]]})
                print("RESULT " + json.dumps({"case": case, "cmp": c, "per_rank": rows}), flush=True)
            for name in res["arms"]:
                paths = [(rr["arms"][name]["replays"], rr["arms"][name]["bcg_executes"]) for rr in allres]
                print("RESULT " + json.dumps({"case": case, "arm": name, "paths_per_rank": paths,
                                              "ms_per_rank": [rr["arms"][name]["ms"] for rr in allres],
                                              "nonfinite_hidden_per_rank":
                                                  [rr["arms"][name]["hidden_nonfinite"] for rr in allres],
                                              "nonfinite_logits_per_rank":
                                                  [rr["arms"][name]["logits_nonfinite"] for rr in allres]}),
                      flush=True)
        return allres

    def verdict(case, allres):
        """Rank 0: identity / determinism / negative control / path, from every rank's results."""
        if RANK != 0:
            return None
        v = {"case": case}
        exp = allres[0]["expect"]

        def all_eq(cmpname, with_fp):
            ok = True
            for rr in allres:
                cc = rr["cmp"].get(cmpname)
                if cc is None:
                    return None
                ok &= cc["logits"]["bitwise"]
                if "hidden" in cc:
                    ok &= cc["hidden"]["bitwise"]
                if with_fp and "layer_fp" in cc:
                    ok &= cc["layer_fp"]["equal"]
            return ok

        fp_a = allres[0]["fp_asserted"]
        v["identity_d8_vs_builtin"] = all_eq("d8_vs_builtin", fp_a)
        v["determinism_d8_vs_d8_rep"] = all_eq("d8_vs_d8_rep", fp_a)
        v["boot_vs_d8"] = all_eq("boot_vs_d8", False)
        for neg in ("neg_bf16", "neg_fp32"):
            if f"{neg}_vs_builtin" in allres[0]["cmp"]:
                per = []
                for rr in allres:
                    cc = rr["cmp"][f"{neg}_vs_builtin"]
                    per.append({"hidden_differs": not cc.get("hidden", {"bitwise": True})["bitwise"],
                                "logits_differ": not cc["logits"]["bitwise"],
                                "layer_fp_differs": not cc.get("layer_fp", {"equal": True})["equal"],
                                "first_layer_diff": cc.get("layer_fp", {}).get("first_layer_diff")})
                v[f"{neg}_detected_all_ranks"] = all(p["hidden_differs"] or p["logits_differ"] or
                                                     (fp_a and p["layer_fp_differs"]) for p in per)
                v[f"{neg}_per_rank"] = per
        ok_path = True
        for rr in allres:
            for name, a in rr["arms"].items():
                if exp == "decode_graph":
                    ok_path &= a["replays"] == [DECODE_B] and a["bcg_executes"] == []
                elif exp == "bcg":
                    ok_path &= a["replays"] == [] and a["bcg_executes"] == [BUCKET]
                else:
                    ok_path &= a["replays"] == [] and a["bcg_executes"] == []
        v["path_" + exp + "_all_ranks_all_arms"] = ok_path
        ok_target = True
        want = "decode" if exp in ("decode_graph",) or case.startswith("A_") else "prefill"
        for rr in allres:
            for name, a in rr["arms"].items():
                tc = a.get("target_calls")
                if tc is None:  # boot: no harness host call
                    continue
                if name == "builtin":
                    ok_target &= tc["decode"] == 0 and tc["prefill"] == 0
                else:
                    other = "prefill" if want == "decode" else "decode"
                    ok_target &= tc[want] > 0 and tc[other] == 0
        v["d8_arms_ran_" + ("DecodeTarget" if want == "decode" else "PrefillTarget") + "_builtin_none"] = ok_target
        v["finite"] = all(a["hidden_nonfinite"] == 0 and a["logits_nonfinite"] == 0
                          for rr in allres for a in rr["arms"].values())
        v["pass"] = bool(v["identity_d8_vs_builtin"] and v["determinism_d8_vs_d8_rep"] and ok_path and ok_target
                         and v["finite"]
                         and v.get("neg_bf16_detected_all_ranks", False))
        print("VERDICT " + json.dumps(v), flush=True)
        return v

    def run_arms(case, batch, real_rows, kind, arms_list, boot=None):
        arms = {}
        if boot is not None:
            arms["boot"] = boot
        for arm in arms_list:
            WD.arm(f"{case}:{arm}", WATCHDOG["step"])
            t0 = dict(targets)
            set_arm(arm)
            if kind == "decode_graph":
                clear_graphs()
                state.fp_rows = real_rows
                capture_decode(batch)
            elif kind == "bcg":
                clear_graphs()
                capture_bcg(BUCKET)
            arms[arm] = forward(batch, real_rows if kind != "bcg" else None, eager=(kind == "eager_decode"))
            arms[arm]["targets"] = {k: targets[k] - t0[k] for k in targets}  # host calls, capture included
            set_arm("d8")
            log(f"{case}:{arm} done ({arms[arm]['ms']} ms, replays {arms[arm]['replays']}, "
                f"bcg {arms[arm]['bcg_executes']})")
        return arms

    verdicts = []
    ARMS5 = ["d8", "builtin", "d8_rep", "neg_bf16", "neg_fp32"]
    ARMS4 = ["d8", "builtin", "d8_rep", "neg_bf16"]
    gen_ids = list(range(1_000_000, 1_000_000 + DECODE_B))

    def alloc_decode_rows(ranks):
        """32 decode rows per rank in ``ranks`` at long KV (the largest length scale that fits on every rank)."""
        lens = [DECODE_KV0 + DECODE_KV_STEP * j for j in range(DECODE_B)]
        for scale in (1.0, 0.97, 0.94, 0.9, 0.85, 0.8):
            ls = [int(n * scale) for n in lens]
            reqs = gen_requests(gen_ids, ls) if RANK in ranks else True
            if agree(reqs is not None):
                return reqs, ls
            if reqs not in (None, True):
                for r in reqs:
                    mgr.free_resources(r)
        raise AssertionError("no KV room for 32 decode rows at long KV")

    def free(reqs):
        for r in reqs:
            mgr.free_resources(r)

    try:
        # ---- A: 32 decode rows per rank at long KV ----------------------------------------------------------------
        WD.arm("alloc A", WATCHDOG["step"])
        gen, record["decode_kv_lens"] = alloc_decode_rows(range(WORLD))
        log("A: 32 decode rows, kv", record["decode_kv_lens"][0], "..", record["decode_kv_lens"][-1])
        batch_a = batch_of(gen=gen)

        # the graphs the engine captured at start-up, before anything is cleared: decode B = 32 and bucket 1,792
        WD.arm("A_graph:boot", WATCHDOG["step"])
        set_arm("d8")
        boot_a = forward(batch_a, DECODE_B)
        boot_a["hidden_valid"] = False  # no harness hook is inside the start-up decode graph
        WD.arm("alloc B", WATCHDOG["step"])
        ctx_b = ctx_request(2_000_000, CTX_NEW) if RANK == 0 else True
        assert agree(ctx_b is not None), "no KV room for the B context"
        batch_b = batch_of(ctx=[ctx_b]) if RANK == 0 else batch_of(gen=gen)
        rows_b = CTX_NEW if RANK == 0 else DECODE_B
        WD.arm("B_bcg:boot", WATCHDOG["step"])
        boot_b = forward(batch_b, None)
        boot_b["hidden_valid"] = True  # the core output passes through the tap hook after the replay

        arms = run_arms("B_bcg", batch_b, rows_b, "bcg", ARMS5, boot=boot_b)
        verdicts.append(verdict("B_bcg", summarize("B_bcg", arms, rows_b, False, "bcg")))
        arms = run_arms("A_graph", batch_a, DECODE_B, "decode_graph", ARMS5, boot=boot_a)
        verdicts.append(verdict("A_graph", summarize("A_graph", arms, DECODE_B, True, "decode_graph")))
        arms = run_arms("A_eager", batch_a, DECODE_B, "eager_decode", ARMS4)
        verdicts.append(verdict("A_eager", summarize("A_eager", arms, DECODE_B, True, "eager")))

        # ---- C: 5 x 1,600 fresh context tokens per rank (8,000: eager) -----------------------------------------------
        WD.arm("alloc C", WATCHDOG["step"])
        free(gen)
        if RANK == 0:
            free([ctx_b])
        ctx_c = [ctx_request(3_000_000 + i, CTX_NEW) for i in range(CTX_PER_RANK)]
        assert agree(all(r is not None for r in ctx_c)), "no KV room for the C contexts"
        batch_c = batch_of(ctx=ctx_c)
        arms = run_arms("C_eager", batch_c, CTX_NEW * CTX_PER_RANK, "eager", ARMS5)
        verdicts.append(verdict("C_eager", summarize("C_eager", arms, CTX_NEW * CTX_PER_RANK, True, "eager")))
        free(ctx_c)

        if RANK == 0:
            main_pass = all(v["pass"] for v in verdicts)
            print("VERDICT_MAIN " + json.dumps({"pass": main_pass, "cases": {v["case"]: v["pass"] for v in verdicts}}),
                  flush=True)
            with open(os.path.join(OUT, "summary.json"), "w") as f:
                json.dump({"verdicts": verdicts, "composition": comp}, f, indent=1)

        # ---- prefix variants: the r4c step shape (each context over a 139,008-token cached prefix) ------------------
        if RUN_PREFIX_CASES:
            WD.arm("alloc Bp", WATCHDOG["step"])
            ctx_bp = ctx_request(4_000_000, CTX_NEW, PREFIX) if RANK == 0 else True
            ok = agree(ctx_bp is not None)
            if ok:
                gen_p, _ = alloc_decode_rows(range(1, WORLD))
                batch_bp = batch_of(ctx=[ctx_bp]) if RANK == 0 else batch_of(gen=gen_p)
                arms = run_arms("Bp_bcg", batch_bp, rows_b, "bcg", ARMS4)
                verdicts.append(verdict("Bp_bcg", summarize("Bp_bcg", arms, rows_b, False, "bcg")))
                free([ctx_bp] if RANK == 0 else gen_p)
            else:
                log0("Bp_bcg skipped: no KV room for the prefixed context on rank 0")
            WD.arm("alloc Cp", WATCHDOG["step"])
            ctx_cp = [ctx_request(5_000_000 + i, CTX_NEW, PREFIX) for i in range(CTX_PER_RANK)]
            if agree(all(r is not None for r in ctx_cp)):
                batch_cp = batch_of(ctx=ctx_cp)
                arms = run_arms("Cp_eager", batch_cp, CTX_NEW * CTX_PER_RANK, "eager", ARMS4)
                verdicts.append(verdict("Cp_eager", summarize("Cp_eager", arms, CTX_NEW * CTX_PER_RANK, True,
                                                              "eager")))
            else:
                log0("Cp_eager skipped: no KV room for 5 prefixed contexts")
    except BaseException:
        record["exception"] = traceback.format_exc()
        with open(os.path.join(OUT, f"rank{RANK}.json"), "w") as f:
            json.dump(record, f, indent=1, default=str)
        raise

    WD.arm("final", WATCHDOG["final"])
    if RANK == 0:
        all_pass = all(v["pass"] for v in verdicts)
        print("VERDICT_ALL " + json.dumps({"pass": all_pass, "cases": {v["case"]: v["pass"] for v in verdicts}}),
              flush=True)
        with open(os.path.join(OUT, "summary.json"), "w") as f:
            json.dump({"verdicts": verdicts, "composition": comp}, f, indent=1)
    with open(os.path.join(OUT, f"rank{RANK}.json"), "w") as f:
        json.dump(record, f, indent=1, default=str)
    W.Barrier()
    log("done")
    sys.stdout.flush()
    os._exit(0)  # skip the engine's teardown (no executor loop ran; nothing to drain)


def main() -> None:
    faulthandler.enable()
    try:
        _main()
    except BaseException:  # one rank's failure would leave the others blocked in a collective: abort the job
        log("EXCEPTION\n" + traceback.format_exc())
        sys.stdout.flush()
        sys.stderr.flush()
        W.Abort(3)


if __name__ == "__main__":
    main()
