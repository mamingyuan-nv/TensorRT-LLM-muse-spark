# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The die-local kernel's L2 prefetch, chosen per GPU from its board part number and per decode step from its batch.

The producer warp of ``k2::k_attnK`` can issue ``prefetch.global.L2`` for the K and V granules two blocks ahead of the
stage it issues (``prefetch`` 2) or not (0). The two kernels compute the same bits (the prefetch changes when bytes
reach L2, never which bytes are read or how they are summed); only their speed differs, by HBM class -- a property of
the board SKU, the third field of the GPU board part number ``699-2G558-<SKU>-<revision>`` (``V/nodeclass``: class =
part number) -- and by the decode batch (the work items per pipe: 144 per request at 141,632 tokens over 424 pipes,
about 5.4 per pipe at batch 16 and 10.9 at 32).

Measured (S7b fix round 1, ``V/jobs/s7b_fix``: the 16-layer lab graph at the served capacity of 4,608 blocks, 6 ABBA
rounds, one GPU per board; d = PF0 - PF2 in us/layer, the median of the paired rounds, positive = the prefetch faster;
two long-context tables per batch, lengths 137,500..142,076 / 140,908..140,925; both kernels faster than S6a's at
every point, 3.6-20.7 us/layer for the one the rule picks):

=====  =====================  =====================  =======================
batch  A hecate0124 0202-TS6  A hecate0217 0200-RC1  B hecate0106 0201-RC5
=====  =====================  =====================  =======================
16     -5.1 / -6.1            -3.8 / -5.1            -14.7 / -16.1
17     -2.5 / -2.5            -1.8 / -1.7            -6.1 / -6.0
18     +5.0 / +1.9            +4.8 / +2.0            -0.1 / -1.5
19     -2.8 / -2.7            -1.7 / -1.5            -13.7 / -15.9
20     -0.8 / -1.4            -0.2 / -0.7            -10.4 / -7.5
21     +2.3 / +2.3            +2.5 / +2.9            -2.3 / -2.7
22     -0.5 / +0.2            +0.7 / +1.1            -14.3 / -13.2
23     +2.1 / +1.6            +2.7 / +2.2            -7.9 / -9.7
24     -0.3 / +2.6            +0.2 / +3.2            -5.2 / -3.3
25-32  +1.7 .. +9.5           +2.6 .. +10.0          -11.3 .. -2.4
=====  =====================  =====================  =======================

The threshold is the pre-registered rule's (``V/jobs/s7b_fix/CRITERIA.md``): the smallest batch T at which the prefetch
is at least 1.0 us/layer faster on both class-A boards and both tables, and from which on it is nowhere more than 0.5
slower: 21, on each board alone and on both. Batch 18 (+1.9 .. +5.0) stays without it because 19 and 20 lose. Class B:
no prefetch at any batch (faster at every measured batch here and on K2's hecate0230, S7b's hecate0258 and the review's
hecate0098). At GSM8K-like lengths (256..2,048 tokens) the prefetch is 0.8-3.1 us/layer slower than none at every batch
on both class-A boards (the rule's cost there; both kernels still beat S6a's by 3.5-10 us/layer). The S7b review
measured the same B-16 loss on hecate0046 / 0194 (finding 1); at batch 32 K2 and S7b measured the prefetch kernel
17.9-23.4 us/layer faster than S6a's on class A, 9.2-12.0 without it.

So class A (SKU 0200, 0202, 1202, 2202) prefetches at batch >= ``PF2_FROM_BATCH["A"]`` and not below; class B (0201)
never. Any other SKU, a part number that is not ``699-2G558-...``, or one that cannot be read: never (the variant
faster than S6a on both classes at every measured batch). The board is read once per device at install time; the
batch is the decode step's (``md.num_seqs``), and a captured decode graph has one batch, so each captured launch
carries one fixed prefetch (the choice is made on the host, outside the kernel). Both are logged: the install line
gives this GPU's choice over the engaged band, the first-use line the first call of each prefetch value. Never read
from the environment.
"""

from __future__ import annotations

import dataclasses
import re
import threading
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

#: Board SKU -> HBM class (``V/nodeclass`` census).
CLASS_BY_SKU: Dict[str, str] = {
    "0200": "A",
    "0202": "A",
    "1202": "A",
    "2202": "A",
    "0201": "B",
}
#: HBM class -> the smallest decode batch whose die-local kernel prefetches ``PREFETCH`` blocks ahead (None: never).
#: Set from the S7b fix's round-1 sweep by the rule pre-registered in ``V/jobs/s7b_fix/CRITERIA.md``.
PF2_FROM_BATCH: Dict[str, Optional[int]] = {
    "A": 21,
    "B": None,
}
#: The prefetch distance (blocks ahead) the rule serves where it prefetches; the library instantiates 0 and 2.
PREFETCH = 2
#: VR board part numbers: 699-2G558-<SKU>-<revision>.
PART_NUMBER = re.compile(r"^699-2G558-(\d{4})-\S+$")


@dataclasses.dataclass(frozen=True)
class BoardChoice:
    """The board read on one GPU and its prefetch rule: ``PREFETCH`` from batch ``pf2_from`` up, else 0."""

    part_number: Optional[str]
    sku: Optional[str]
    hbm_class: str  # "A", "B" or "unknown"
    pf2_from: Optional[int]  # the smallest batch that prefetches; None: no batch does
    source: str  # "nvml", or why the part number is unknown

    def prefetch_at(self, batch: int) -> int:
        """The prefetch distance of a decode step of ``batch`` requests on this GPU."""
        return PREFETCH if self.pf2_from is not None and int(batch) >= self.pf2_from else 0

    def by_batch(self, batches: Iterable[int]) -> List[Tuple[int, int, int]]:
        """``(first batch, last batch, prefetch)`` runs over ``batches`` (sorted, consecutive batches merged)."""
        runs: List[Tuple[int, int, int]] = []
        for batch in sorted(set(int(b) for b in batches)):
            prefetch = self.prefetch_at(batch)
            if runs and runs[-1][2] == prefetch and runs[-1][1] == batch - 1:
                runs[-1] = (runs[-1][0], batch, prefetch)
            else:
                runs.append((batch, batch, prefetch))
        return runs

    def describe(self, batches: Iterable[int]) -> str:
        """The install line's words for this GPU's choice over ``batches`` (the engaged band)."""
        runs = self.by_batch(batches)
        served = {prefetch for _, _, prefetch in runs}
        if served == {0}:
            state = "off"
        elif served == {PREFETCH}:
            state = f"{PREFETCH} blocks ahead"
        else:
            state = f"{PREFETCH} blocks ahead at batch >= {self.pf2_from}, off below"
        table = ", ".join(f"{p} at {a}..{b}" if a != b else f"{p} at {a}" for a, b, p in runs)
        if self.sku is not None and self.hbm_class != "unknown":
            board = f"board {self.part_number} (SKU {self.sku}, class {self.hbm_class})"
        elif self.part_number is not None:
            board = f"board {self.part_number} (not a known VR SKU: the default)"
        else:
            board = f"board part number unknown ({self.source}: the default)"
        return f"L2 prefetch {state} [prefetch={table}]: {board}"


def choose(part_number: Optional[str], source: str = "nvml") -> BoardChoice:
    """The prefetch rule of a board part number (``None``: unknown)."""
    text = part_number.strip() if isinstance(part_number, str) else None
    match = PART_NUMBER.match(text) if text else None
    if match is None:
        return BoardChoice(text or None, None, "unknown", None, source)
    sku = match.group(1)
    hbm_class = CLASS_BY_SKU.get(sku, "unknown")
    return BoardChoice(text, sku, hbm_class, PF2_FROM_BATCH.get(hbm_class), source)


def _nvml_handle(nvml: Any, device: torch.device) -> Any:
    """This torch device's NVML handle: by UUID (independent of ``CUDA_VISIBLE_DEVICES``), else by PCI bus id."""
    props = torch.cuda.get_device_properties(device)
    uuid = str(getattr(props, "uuid", "") or "")
    if uuid:
        name = uuid if uuid.startswith(("GPU-", "MIG-")) else f"GPU-{uuid}"
        try:
            return nvml.nvmlDeviceGetHandleByUUID(name)
        except (TypeError, nvml.NVMLError):
            try:
                return nvml.nvmlDeviceGetHandleByUUID(name.encode())
            except (TypeError, nvml.NVMLError):
                pass
    bus = getattr(props, "pci_bus_id", None)
    dev = getattr(props, "pci_device_id", None)
    dom = getattr(props, "pci_domain_id", None)
    if bus is None or dev is None or dom is None:
        raise LookupError("no UUID match and no PCI location in the device properties")
    return nvml.nvmlDeviceGetHandleByPciBusId(f"{int(dom):08X}:{int(bus):02X}:{int(dev):02X}.0")


def read_part_number(device: torch.device) -> Tuple[Optional[str], str]:
    """``(board part number, "nvml")``, or ``(None, why not)``."""
    try:
        import pynvml as nvml
    except Exception as error:  # noqa: BLE001 - any import failure means "unknown"
        return None, f"pynvml not importable: {type(error).__name__}"
    try:
        try:
            nvml.nvmlDeviceGetCount()
        except nvml.NVMLError_Uninitialized:
            nvml.nvmlInit()
        value = nvml.nvmlDeviceGetBoardPartNumber(_nvml_handle(nvml, device))
    except Exception as error:  # noqa: BLE001 - NVML errors, lookup failures: "unknown"
        return None, f"NVML: {type(error).__name__}: {error}"
    if isinstance(value, bytes):
        value = value.decode(errors="replace")
    return (str(value).strip() or None), "nvml"


_LOCK = threading.Lock()
_CHOICES: Dict[int, BoardChoice] = {}


def board_choice(device: Optional[torch.device] = None) -> BoardChoice:
    """This GPU's rule, read once per device index."""
    device = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    with _LOCK:
        found = _CHOICES.get(index)
    if found is not None:
        return found
    part_number, source = read_part_number(torch.device("cuda", index))
    found = choose(part_number, source)
    with _LOCK:
        _CHOICES.setdefault(index, found)
        return _CHOICES[index]
