# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Is an NVLS (in-switch reduction) form of the 128..256-row post-attention hop worth building? (lab-run, gen_tep8)

    srun -N2 --ntasks-per-node=4 --mpi=pmix python3 _nvls_probe.py --out DIR --algo NVLS [--rows 128,192,248]

Not collected by pytest. TP8 over two trays, F11 decode environment. Per row count, one CUDA graph of ``--reps``
back-to-back calls, replayed (``Harness.time``: median microseconds per call, the slowest rank):

* ``served``: the F11 hop of that row count (``_transport_matrix``'s ``HopWideDirect`` where it takes the rows, else
  ``HopWide``): the projection partial's all-reduce (Lamport two-shot over multicast, ingress ~2 x 7/8 x rows x
  16 KiB a rank) plus the gated residual join and pre-FFN norm.
* ``nccl_<algo>``: NCCL's all-reduce of the same BF16 [rows, 8192] partial, ``NCCL_ALGO`` = ``--algo`` (``NVLS``:
  the switch reduces, ingress ~1 x rows x 16 KiB a rank; ``Ring`` / ``default`` for reference). The all-reduce alone,
  no join: NCCL's figure is an upper bound of what an NVLS transport inside the hop kernel would cost.

Reading: if ``nccl_NVLS`` at 192..248 rows is already well under ``served`` (which also carries the join, ~2-3 us),
a fused NVLS hop is worth its kernel; if not, the hop's transport is latency- not bandwidth-bound and NVLS is out.
NCCL sums in its own order: tolerance class, timing only here.
"""

from __future__ import annotations

import argparse
import os
import socket
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--algo", default="NVLS")
ap.add_argument("--rows", default="128,192,248")
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--replays", type=int, default=50)
A = ap.parse_args()
if A.algo != "default":
    os.environ["NCCL_ALGO"] = A.algo  # read at communicator init: one algorithm per process
os.environ.setdefault("NCCL_NVLS_ENABLE", "1")

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _transport_matrix as tm  # noqa: E402
from _transport_harness import Harness  # noqa: E402

HIDDEN = 8192


class NcclAllReduce:
    def __init__(self, h, rows):
        self.rows = rows
        g = h.generator("nvls", rows, 0)
        self.inputs = dict(partial=torch.randn(rows, HIDDEN, device=h.device, dtype=torch.bfloat16, generator=g))

    def __call__(self):
        dist.all_reduce(self.inputs["partial"])
        return dict(partial=self.inputs["partial"])

    def describe(self):
        return f"torch.distributed NCCL all_reduce bf16 [{self.rows}, {HIDDEN}], NCCL_ALGO={os.environ.get('NCCL_ALGO')}"


def _free_port():
    s = socket.socket()
    s.bind(("", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def main() -> int:
    torch.set_grad_enabled(False)
    h = Harness(tag="nvls")
    addr = h.comm.bcast((socket.gethostbyname(socket.gethostname()), _free_port()) if h.rank == 0 else None, root=0)
    dist.init_process_group("nccl", init_method=f"tcp://{addr[0]}:{addr[1]}", rank=h.rank, world_size=h.world,
                            device_id=h.device)
    h.emit(dict(what="setup", world=h.world, algo=A.algo, nccl=".".join(map(str, torch.cuda.nccl.version())),
                env={k: v for k, v in sorted(os.environ.items()) if k.startswith("NCCL_")}))
    for rows in [int(r) for r in A.rows.split(",") if r]:
        nc = NcclAllReduce(h, rows)
        for _ in range(3):
            nc()
        torch.cuda.synchronize()
        try:
            h.time("nccl", rows, f"nccl_{A.algo}", nc, reps=A.reps, replays=A.replays,
                   extra=dict(bytes=rows * HIDDEN * 2))
        except Exception as exc:  # noqa: BLE001
            h.emit(dict(what="nccl_failed", rows=rows, error=repr(exc)[:400]))
        try:
            ref = tm.HopWide(h, rows)
            obj = tm.HopWideDirect(h, rows, ref.inputs) if tm.HopWideDirect.takes(h, rows) else ref
            h.time("hop_wide", rows, "served", obj, reps=A.reps, replays=A.replays)
        except Exception as exc:  # noqa: BLE001
            h.emit(dict(what="served_failed", rows=rows, error=repr(exc)[:400]))
    h.barrier()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
