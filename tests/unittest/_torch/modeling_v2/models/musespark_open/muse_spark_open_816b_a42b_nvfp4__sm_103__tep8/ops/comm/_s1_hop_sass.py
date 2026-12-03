# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""S1 H1-C resource and SASS gate (lab-run, one GPU, compile only): the served direct consumer (``_WideDirectKernel``,
two-row wide map) and the H1-C two-rows-per-thread consumer (``ops/team/s1_hop``), compiled with the DSL's keep
options; reports each kernel's registers / local memory / spills (``cuobjdump -res-usage``) and its floating-point
and shuffle instruction census (opcode with modifiers), the SHFL.BFLY mask sequence and the FP opcode sequence in
program order.

    python3 _s1_hop_sass.py --out DIR      (only the first task of an srun does the work)

Gate (gen_dep16 S1_DESIGN H1 review item 4): every row of the two-row kernel must run the reference thread's
statements, so its FP census must be exactly twice the reference's for the per-row work, its BFLY masks the
reference's sequence twice, and 0 B of local memory / no spills at <= 64 registers (``min_blocks_per_mp = 4``).
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import subprocess
import sys

F11 = "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep8"
EPS = 1e-5

FP = re.compile(r"\b(FFMA|FADD|FMUL|FMNMX|MUFU|F2FP|F2F|FSETP|HADD2|HFMA2|HMUL2)(\.[A-Z0-9_.]+)?\b")
SHFL = re.compile(r"\bSHFL\.(BFLY|DOWN|UP|IDX)\S*\s+[^,]+,\s*[^,]+,\s*([^,]+),")


def census(sass: str) -> dict:
    ops = collections.Counter()
    seq = []
    bfly = []
    for line in sass.splitlines():
        m = FP.search(line)
        if m:
            op = m.group(1) + (m.group(2) or "")
            ops[op] += 1
            seq.append(op)
        s = SHFL.search(line)
        if s:
            ops["SHFL." + s.group(1)] += 1
            if s.group(1) == "BFLY":
                bfly.append(s.group(2).strip())
    return dict(ops=dict(sorted(ops.items())), bfly=bfly, fp_sequence_len=len(seq), fp_sequence=seq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if int(os.environ.get("SLURM_PROCID", "0")) != 0:
        return 0
    import torch

    torch.cuda.set_device(0)
    import cutlass.cute as cute

    state = {"dir": None}
    orig = cute.compile

    def keep(*args, **kwargs):
        opts = kwargs.pop("options", "") or ""
        d = state["dir"]
        os.makedirs(d, exist_ok=True)
        kwargs["options"] = f"{opts} --keep-ptx --keep-cubin --keep-sass --dump-dir {d}".strip()
        return orig(*args, **kwargs)

    cute.compile = keep
    wide = __import__(F11 + ".ops.allreduce.post_attn_hop_wide", fromlist=["x"])
    s1 = __import__(F11 + ".ops.team.s1_hop", fromlist=["x"])
    report = {}
    builds = {
        "reference_wide_direct": lambda: wide._compiled_direct(0, 8, True, EPS, EPS, False, True, True, 256, True, 0,
                                                               True, True),
        "s1_two_row_direct": lambda: s1._compiled(0, 8, True, EPS, EPS, False, True, True, 256, 0, True, True),
    }
    for name, build in builds.items():
        d = os.path.join(a.out, name)
        state["dir"] = d
        try:
            build()
        except Exception as exc:  # noqa: BLE001
            report[name] = dict(error=repr(exc)[:2000])
            continue
        cubins = sorted(glob.glob(os.path.join(d, "**", "*.cubin"), recursive=True))
        sass_files = sorted(glob.glob(os.path.join(d, "**", "*.sass"), recursive=True))
        entry = dict(cubins=cubins, sass_files=sass_files)
        if cubins:
            try:
                res = subprocess.run(["cuobjdump", "-res-usage", cubins[-1]], capture_output=True, text=True,
                                     timeout=120)
                entry["res_usage"] = res.stdout[-3000:] + res.stderr[-500:]
            except Exception as exc:  # noqa: BLE001
                entry["res_usage"] = repr(exc)
            if not sass_files:
                try:
                    res = subprocess.run(["cuobjdump", "-sass", cubins[-1]], capture_output=True, text=True,
                                         timeout=300)
                    p = os.path.join(d, "dumped.sass")
                    open(p, "w").write(res.stdout)
                    sass_files = [p]
                except Exception as exc:  # noqa: BLE001
                    entry["sass_error"] = repr(exc)
        if sass_files:
            text = open(sass_files[-1]).read()
            c = census(text)
            entry.update(ops=c["ops"], bfly=c["bfly"], fp_sequence_len=c["fp_sequence_len"])
            with open(os.path.join(d, "fp_sequence.txt"), "w") as f:
                f.write("\n".join(c["fp_sequence"]))
        report[name] = entry
        print(f"SASS {name}: " + json.dumps({k: v for k, v in entry.items() if k not in ("fp_sequence",)})[:4000],
              flush=True)
    ref, new = report.get("reference_wide_direct", {}), report.get("s1_two_row_direct", {})
    if "ops" in ref and "ops" in new:
        diff = {}
        for op in sorted(set(ref["ops"]) | set(new["ops"])):
            r, n = ref["ops"].get(op, 0), new["ops"].get(op, 0)
            diff[op] = dict(reference=r, two_row=n, ratio=round(n / r, 3) if r else None)
        report["compare"] = dict(ops=diff, bfly_reference=ref.get("bfly"), bfly_two_row=new.get("bfly"))
        print("SASS compare: " + json.dumps(report["compare"]), flush=True)
    with open(os.path.join(a.out, "sass_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
