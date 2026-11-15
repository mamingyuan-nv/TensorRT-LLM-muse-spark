#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""pool_ledger.py <run_dir> [--traces traces.jsonl] [--pool-gib N] [--ctx-log F ...] [--master-log F]

Why did each prefill request recompute tokens? The per-request pool ledger of a Muse DEP8 disaggregated AgentX run
(method: V/oci1109/POOL_DEEPDIVE.md sections 1, 2 and 7.2). CPU only, streaming, peak RSS ~1 GiB (the trace pass).

Inputs, found under <run_dir> (srtctl layout, hecate and OCI alike):
  client      logs/agentic/*/aiperf_artifacts/profile_export.jsonl (one row per request; the profiling phase is
              the window)
  ctx logs    logs/*prefill*.out (all ranks of each ctx worker), or --ctx-log
  master      logs/*mooncake-master*.out (pool capacity, eviction batches), or --master-log
  traces      the AgentX trace file with 64-token hash_ids, for the trace-exact ideal: --traces, else looked up under
              <study>/cache/<run name>/hub, <study>/hf_cache/hub, $HF_HOME/hub. Without it the ideal falls back to the
              previous prompt (approximate, flagged in the output).

Output (plain text):
  1. ledger: computed tokens per request (U) against the trace-exact ideal, the loss split by class in the order of
     POOL_DEEPDIVE 2.2 (rounding, first turn, shrink, rewind residue, capacity under a conversation LRU at the pool's
     usable size, save not landed, newest end unusable with an older end used / with every end gone).
  2. newest-end-unusable (NEU) rate of continuation turns by the gap T = this start - previous prompt's ctx end
     (POOL_DEEPDIVE 2.3), over the window and before the pool's first eviction batch.
  3. server counters over the window: copy-on-save copied / dropped pages, lookup outcomes, endpoint GC.
  4. with ledger lines (code s8gb300 on; TRTLLM_MOONCAKE_STORE_LEDGER, default on): each server request joined to its
     client row (same prompt length, finished within the client's [start, start + TTFT]), and every NEU turn given a
     measured cause from the previous turn's prompt-end save line and the GC lines, first match wins:
       ring_window   the ring cut window pages of the previous end (copy-on-save drop)
       ring_fa       the ring cut full-attention pages of the previous turn (its chain stops below its end)
       put_failed    the previous end's save item did not store every page (failed put / batch)
       save_late     this turn looked up before the previous end's put retired
       lookup_failed this turn's probe failed
       gc_removed    another request that resumed from the previous end had its window removed before this turn
       evicted?      none of the above, and a Mooncake eviction batch ran between the save and this turn
       unexplained   none of the above and no eviction batch: a second mechanism
       unjoined      the previous turn's save line was not found (no join, or no end saved)
     The first two are the copy-on-save ring (H1); the rest is a second mechanism. Old runs without the lines get
     sections 1-3 only (the deep dive's inference).
  5. pass lines for final-b (POOL_DEEPDIVE 7.2): copy-on-save drops < 1 %; NEU plateau (T 40-600 s) < 5 % (PASS),
     > 20 % (a second, non-ring cause); loss vs ideal < 2,000 tok/req; capacity class < 300 tok/req.
"""

import argparse
import bisect
import collections
import datetime
import glob
import json
import os
import re
import sys

TPB = 32  # tokens per KV block
FA_GIB_PER_TOKEN = 32 / 2**20  # 16 full-attention layers: 1 MiB page / 32 tokens
END_UNIT_GIB = 80 * 3014656 / 2**30  # one prompt end's window unit: 64 window + 16 tail blocks of 2,875 KiB
REWIND = 1056  # lookup rewind (1,024) + one block: a loss this small is the rewind residue
GC_DELAY_S = 75.0
GAP_BINS = (5, 10, 20, 40, 60, 75, 90, 120, 180, 300, 600, 1200, float("inf"))
PLATEAU = (40.0, 600.0)
H1_CAUSES = ("ring_window", "ring_fa")
CAUSES = H1_CAUSES + ("put_failed", "save_late", "lookup_failed", "gc_removed", "evicted?", "unexplained", "unjoined")


def f32(tokens):
    return tokens // TPB * TPB


# ---- inputs ----


def find_inputs(run, args):
    logs = os.path.join(run, "logs")
    client = sorted(glob.glob(os.path.join(logs, "agentic", "*", "aiperf_artifacts", "profile_export.jsonl")))
    if not client:
        client = [p for p in glob.glob(os.path.join(run, "**", "profile_export.jsonl"), recursive=True)
                  if "perf_dashboard_bundle" not in p]
    ctx = args.ctx_log or sorted(glob.glob(os.path.join(logs, "*prefill*.out")))
    master = args.master_log or (sorted(glob.glob(os.path.join(logs, "*mooncake-master*.out"))) or [None])[0]
    traces = args.traces
    if traces is None:
        study = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(run))))
        name = os.path.basename(os.path.dirname(os.path.abspath(run)))
        hubs = [os.path.join(study, "cache", name, "hub"), os.path.join(study, "hf_cache", "hub")]
        if os.environ.get("HF_HOME"):
            hubs.append(os.path.join(os.environ["HF_HOME"], "hub"))
        for hub in hubs:
            hits = glob.glob(os.path.join(hub, "datasets--semianalysisai--cc-traces-weka-*", "snapshots", "*",
                                          "traces.jsonl"))
            if hits:
                traces = sorted(hits)[-1]
                break
    if not client:
        sys.exit(f"no profile_export.jsonl under {run}")
    return client[0], ctx, master, traces


class Req:
    __slots__ = ("s", "ttft", "conv", "phase", "isl", "ca", "trace", "outer", "inner", "prev", "fa", "mu", "pp",
                 "server")

    def __init__(self, s, ttft, conv, phase, isl, ca, trace, outer, inner):
        self.s, self.ttft, self.conv, self.phase, self.isl, self.ca = s, ttft, conv, phase, isl, ca
        self.trace, self.outer, self.inner = trace, outer, inner
        self.prev = None
        self.fa = self.mu = None
        self.pp = 0
        self.server = None

    @property
    def done(self):
        """Approximate ctx end: start + TTFT (the store happens there)."""
        return self.s + max(self.ttft, 0.05)


def read_client(path):
    rows, convs = [], {}
    with open(path) as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            md, m = d.get("metadata", {}), d.get("metrics", {})
            start = md.get("request_start_ns")
            if start is None:
                continue

            def value(key):
                return (m.get(key) or {}).get("value")

            conv = convs.setdefault(md.get("conversation_id"), len(convs))
            rows.append(Req(start / 1e9, (value("time_to_first_token") or 0) / 1000, conv, md.get("benchmark_phase"),
                            int(value("input_sequence_length") or 0), int(value("usage_prompt_cache_read_tokens") or 0),
                            md.get("source_trace_id"), md.get("source_outer_idx"), md.get("source_inner_idx")))
    rows.sort(key=lambda r: r.s)
    last = {}
    for r in rows:
        r.prev = last.get(r.conv)
        last[r.conv] = r
    return rows


# ---- ideal ----


def trace_ideal(rows, path):
    """POOL_DEEPDIVE A2: per request, fa (LCP with any completed prompt of its trace) and mu (deepest stored end that
    is a full prefix, or a point <= 8 blocks below an end, A7), in tokens; pp = previous prompt is a full prefix."""
    need = collections.defaultdict(list)
    for r in rows:
        if r.trace is not None:
            need[r.trace].append(r)
    stats = collections.Counter()
    with open(path) as f:
        for line in f:
            i = line.find('"id":"')
            if i < 0:
                continue
            tid = line[i + 6:line.index('"', i + 6)]
            if tid not in need:
                continue
            trace = json.loads(line)
            del line
            block = trace.get("block_size", 64)
            reqs, entries = need.pop(tid), trace["requests"]
            seq = {}
            for r in reqs:
                try:
                    x = entries[r.outer] if r.inner is None else entries[r.outer]["requests"][r.inner]
                    seq[id(r)] = (x["hash_ids"], x["in"])
                except (IndexError, KeyError, TypeError):
                    stats["unmapped"] += 1
            del trace, entries
            events = sorted([(r.s, 0, n, r) for n, r in enumerate(reqs) if id(r) in seq]
                            + [(r.done, 1, n, r) for n, r in enumerate(reqs) if id(r) in seq],
                            key=lambda e: (e[0], e[1], e[2]))
            trie = {}
            for _, kind, _, r in events:
                hashes, tin = seq[id(r)]
                if kind == 1:
                    node = trie
                    for b in hashes:
                        node = node.setdefault(b, {})
                    node[-1] = True
                    continue
                node, lcp, best_end = trie, 0, 0
                for b in hashes:
                    if -1 in node:
                        best_end = lcp
                    nxt = node.get(b)
                    if nxt is None:
                        break
                    node, lcp = nxt, lcp + 1
                else:
                    if -1 in node:
                        best_end = lcp
                a7 = best_end
                if lcp > best_end and _end_within(node, 8):
                    a7 = lcp
                ratio = r.isl / max(1, tin)
                r.fa = min(r.isl, int(lcp * block * ratio))
                r.mu = min(r.isl, int(a7 * block * ratio))
                p = r.prev
                if p is not None and id(p) in seq:
                    hp = seq[id(p)][0]
                    r.pp = int(len(hp) <= len(hashes) and hashes[:len(hp)] == hp)
                stats["mapped"] += 1
            del trie, seq
    stats["unmapped"] += sum(len(v) for v in need.values())
    return stats


def _end_within(node, depth):
    stack = [(node, 0)]
    while stack:
        nd, d = stack.pop()
        if d > depth:
            continue
        if -1 in nd and d > 0:
            return True
        stack.extend((child, d + 1) for key, child in nd.items() if key != -1)
    return False


def prev_prompt_ideal(rows):
    """Fallback without the trace: resume at the previous prompt's end when this prompt is not shorter."""
    for r in rows:
        p = r.prev
        r.pp = int(p is not None and r.isl >= p.isl)
        r.mu = r.fa = f32(p.isl) if r.pp else 0


# ---- logs ----

CTX_TS = re.compile(r"^\[(\d\d)/(\d\d)/(\d{4})-(\d\d):(\d\d):(\d\d)\]")
MASTER_TS = re.compile(r"^[IWE](\d\d)(\d\d) (\d\d):(\d\d):(\d\d)")


def log_offset(path, stamp):
    """Seconds to add to a log's naive timestamps (read as UTC) to get epoch: the file's mtime against its last stamp,
    rounded to 15 minutes (time zones)."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        f.seek(max(0, size - (1 << 20)))
        tail = f.read().decode("utf-8", "replace").splitlines()
    for line in reversed(tail):
        naive = stamp(line, datetime.datetime.fromtimestamp(os.path.getmtime(path)).year)
        if naive is not None:
            return round((os.path.getmtime(path) - naive) / 900) * 900
    return 0


def ctx_stamp(line, _year=None):
    m = CTX_TS.match(line)
    if not m:
        return None
    mo, d, y, hh, mm, ss = map(int, m.groups())
    return datetime.datetime(y, mo, d, hh, mm, ss, tzinfo=datetime.timezone.utc).timestamp()


def master_stamp(line, year):
    m = MASTER_TS.match(line)
    if not m:
        return None
    mo, d, hh, mm, ss = map(int, m.groups())
    return datetime.datetime(year, mo, d, hh, mm, ss, tzinfo=datetime.timezone.utc).timestamp()


COS = re.compile(r"copy-on-save: (\d+) passes, (\d+) pages copied \(([\d.]+) GiB\), (\d+) dropped")
LOOKUPS = re.compile(r"\[RANK (\d+)\].*? lookups: (\d+) lookups \(full (\d+), rewound (\d+), recovered (\d+), "
                     r"window_miss (\d+), fa_miss (\d+)\)")
GC = re.compile(r"\[RANK (\d+)\] mooncake-store rank \d+ endpoint GC: queued (\d+), removed (\d+), refused (\d+)")
SAVES = re.compile(r"\[RANK (\d+)\] mooncake-store rank \d+ saves: \d+ batches, (\d+) pages written .*?, (\d+) already stored")
LEDGER = "mooncake-store ledger "


def read_ctx(paths, ta, tb):
    """Counters in [ta, tb] (epoch) and every ledger line, streamed."""
    counters = collections.Counter()
    gc_before, gc_end = {}, {}
    req, save, gc = [], {}, collections.defaultdict(list)
    for path in paths:
        offset = log_offset(path, ctx_stamp)
        with open(path, errors="replace") as f:
            for line in f:
                if "mooncake-store" not in line:
                    continue
                i = line.find(LEDGER)
                if i >= 0:
                    kind, _, rest = line[i + len(LEDGER):].partition(": ")
                    fields = dict(item.split("=", 1) for item in rest.split() if "=" in item)
                    if kind == "req":
                        req.append(fields)
                    elif kind == "save":
                        _merge_save(save, fields)
                    elif kind == "gc":
                        gc[fields.get("req")].append((float(fields["t"]), int(fields["removed"])))
                    continue
                t = ctx_stamp(line)
                if t is None:
                    continue
                t += offset
                x = GC.search(line)
                if x:
                    key = (path, x[1])
                    if t < ta:
                        gc_before[key] = (int(x[2]), int(x[3]), int(x[4]))
                    if t <= tb:
                        gc_end[key] = (int(x[2]), int(x[3]), int(x[4]))
                    continue
                if not ta <= t <= tb:
                    continue
                x = COS.search(line)
                if x:
                    counters["cos_pages"] += int(x[2])
                    counters["cos_dropped"] += int(x[4])
                    continue
                x = LOOKUPS.search(line)
                if x:
                    for name, v in zip(("lookups", "full", "rewound", "recovered", "window_miss", "fa_miss"),
                                       x.groups()[1:]):
                        counters["lk_" + name] += int(v)
                    counters[f"lk_rank{x[1]}"] += int(x[2])
                    continue
                x = SAVES.search(line)
                if x:
                    counters["put_written"] += int(x[2])
                    counters["put_present"] += int(x[3])
    for key, end in gc_end.items():
        before = gc_before.get(key, (0, 0, 0))
        for name, a, b in zip(("gc_queued", "gc_removed", "gc_refused"), end, before):
            counters[name] += a - b
    return counters, req, save, gc


def _merge_save(save, fields):
    """One save line per request and rank; under tensor parallelism every rank saves its shard of the end, which is
    whole only if every rank's is: keep the worst (fewest window pages, most cut / missing, latest)."""
    seen = save.get(fields.get("req"))
    if seen is None:
        save[fields.get("req")] = fields
        return

    def frac(line):
        stored, listed = (int(x) for x in line["window"].split("/"))
        return stored / listed if listed else 1.0

    if frac(fields) < frac(seen):
        seen["window"] = fields["window"]
    for key in ("fa_dropped", "put_missing", "dropped"):
        seen[key] = str(max(int(seen.get(key, 0)), int(fields.get(key, 0))))
    seen["t"] = str(max(float(seen["t"]), float(fields["t"])))


def read_master(path):
    """(usable pool GiB, sorted eviction batch times in epoch)."""
    if path is None:
        return None, []
    units = {"B": 2**-30, "KB": 2**-20, "MB": 2**-10, "GB": 1.0, "TB": 1024.0}  # Mooncake prints binary units
    capacity, ratio, evictions = 0.0, 0.97, []
    year = datetime.datetime.fromtimestamp(os.path.getmtime(path)).year
    offset = log_offset(path, master_stamp)
    storage = re.compile(r"Mem Storage: [\d.]+ \w+ / ([\d.]+) (\w+)")
    with open(path, errors="replace") as f:
        for line in f:
            if "Mem Storage" in line:
                m = storage.search(line)
                if m and m[2] in units:
                    capacity = max(capacity, float(m[1]) * units[m[2]])
            elif "EVICT-RESULT" in line:
                t = master_stamp(line, year)
                if t is not None:
                    evictions.append(t + offset)
            elif "eviction_high_watermark_ratio=" in line:
                m = re.search(r"eviction_high_watermark_ratio=([\d.]+)", line)
                if m:
                    ratio = float(m[1])
    return (capacity * ratio if capacity else None), sorted(evictions)


# ---- classification ----


def lru_lost(rows, capacity_gib):
    """POOL_DEEPDIVE A3: requests whose conversation a conversation-granular LRU of `capacity_gib` had evicted."""
    events = sorted([(r.s, 0, n, r) for n, r in enumerate(rows)] + [(r.done, 1, n, r) for n, r in enumerate(rows)],
                    key=lambda e: (e[0], e[1], e[2]))
    lru, size, used, lost = collections.OrderedDict(), {}, 0.0, set()
    for _, kind, _, r in events:
        c = r.conv
        if kind == 0:
            if c in lru:
                lru.move_to_end(c)
            elif r.prev is not None:
                lost.add(id(r))
            continue
        s = f32(r.isl) * FA_GIB_PER_TOKEN + END_UNIT_GIB
        if c in lru:
            used -= size[c]
        size[c], lru[c] = s, True
        lru.move_to_end(c)
        used += s
        while used > capacity_gib and lru:
            v, _ = lru.popitem(last=False)
            used -= size.pop(v)
    return lost


def older_ends(r):
    ends, q = [], r.prev.prev
    while q is not None:
        ends.append(f32(q.isl))
        q = q.prev
    return ends


def classify(r, lost):
    """POOL_DEEPDIVE A3 order; None when there is no loss."""
    loss = r.mu - r.ca
    if loss <= 0:
        return None
    p = r.prev
    if loss <= 96:
        return "L0 block rounding (<= 96 tok)"
    if p is None:
        return "L3 first turn: another conversation's in-trace end not used"
    if r.isl < p.isl:
        return "L4 shrink turn: A7 tail / older end not used"
    if loss <= REWIND:
        return "L5 rewind residue (<= 1,056 tok)"
    if id(r) in lost:
        return "L2a capacity: whole conversation evicted (conversation LRU at the usable pool)"
    gap = r.s - p.done
    if gap < 1.0:
        return "L2b save not landed (gap < 1 s)"
    ca, ends = r.ca, older_ends(r)
    if ca in ends or any(0 < e - ca <= REWIND for e in ends):
        return "L1 newest end unusable, older end used (partial)"
    if gap >= GC_DELAY_S:
        return "L2c newest end unusable, every end gone, gap >= 75 s"
    return "L2d newest end unusable, every end gone, gap < 75 s"


def neu_state(r):
    """For a continuation grow turn whose previous prompt is a full prefix: ok / older / full / other (a12)."""
    loss = r.mu - r.ca
    if loss <= REWIND:
        return "ok"
    ends = older_ends(r)
    if r.ca in ends or any(0 < e - r.ca <= REWIND for e in ends):
        return "older"
    return "full" if r.ca < 0.1 * r.mu else "other"


def continuation(r):
    return r.mu is not None and r.prev is not None and r.pp and r.isl >= r.prev.isl


def gap_bin(gap):
    return next(b for b in GAP_BINS if gap < b)


# ---- server join and causes ----


def ledger_clock_offset(rows, req_lines, save, gc):
    """Put the ledger's epoch stamps (ctx node clock) on the client's clock, in place; returns the shift applied.

    A request's ledger line is written when its ctx prefill finishes, just before the client sees its first token, so
    t - (client start + TTFT) is ~0 on synchronised clocks. Its median over the lines (each against the nearest client
    row of the same prompt length) is the clock offset between the ctx node and the client node; it is applied when it
    exceeds 1 s (OCI 1699942: -8.3 s, which put every line outside the join window).
    """
    by_isl = collections.defaultdict(list)
    for r in rows:
        by_isl[r.isl].append(r.s + r.ttft)
    for ends in by_isl.values():
        ends.sort()
    deltas = []
    for line in req_lines:
        ends = by_isl.get(int(line.get("isl", -1)))
        if not ends:
            continue
        t = float(line["t"])
        i = bisect.bisect_left(ends, t)
        near = [ends[j] for j in (i - 1, i) if 0 <= j < len(ends)]
        deltas.append(min((t - e for e in near), key=abs))
    if not deltas:
        return 0.0
    deltas.sort()
    shift = deltas[len(deltas) // 2]
    if abs(shift) <= 1.0:
        return 0.0
    for line in req_lines:
        line["t"] = str(float(line["t"]) - shift)
    for line in save.values():
        line["t"] = str(float(line["t"]) - shift)
    for owner in gc:
        gc[owner] = [(t - shift, removed) for t, removed in gc[owner]]
    return shift


def join_server(rows, req_lines):
    """Attach each server request line to its client row: same prompt length, server finish within
    [start - 1 s, start + TTFT + 5 s], nearest start first; one-to-one."""
    by_isl = collections.defaultdict(list)
    for r in rows:
        by_isl[r.isl].append(r)
    starts = {isl: [r.s for r in rs] for isl, rs in by_isl.items()}
    joined = agree = 0
    for line in req_lines:
        try:
            isl, t = int(line["isl"]), float(line["t"])
        except (KeyError, ValueError):
            continue
        rs = by_isl.get(isl)
        if not rs:
            continue
        hi = bisect.bisect_right(starts[isl], t + 1.0)
        best = None
        for r in reversed(rs[max(0, hi - 8):hi]):
            if r.server is None and r.s - 1.0 <= t <= r.s + r.ttft + 5.0:
                best = r
                break
        if best is None:
            continue
        best.server = line
        joined += 1
        agree += int(line.get("resume") == str(best.ca))
    return joined, agree


def cause_of(r, save, gc, resumed_from, evictions):
    p = r.prev
    prev_line = p.server if p is not None else None
    s = save.get(prev_line["req"]) if prev_line is not None else None
    if s is None:
        return "unjoined"
    stored, listed = (int(x) for x in s["window"].split("/"))
    if stored < listed:
        return "ring_window"
    if int(s.get("fa_dropped", 0)):
        return "ring_fa"
    if int(s.get("put_missing", 0)):
        return "put_failed"
    saved_at = float(s["t"])
    if saved_at > r.s:
        return "save_late"
    if r.server is not None and r.server.get("reason") == "probe_failed":
        return "lookup_failed"
    for owner in resumed_from.get(s.get("end_hash"), ()):
        if r.server is not None and owner == r.server.get("req"):
            continue
        if any(t < r.s and removed > 0 for t, removed in gc.get(owner, ())):
            return "gc_removed"
    i = bisect.bisect_right(evictions, saved_at)
    if i < len(evictions) and evictions[i] < r.s:
        return "evicted?"
    return "unexplained"


# ---- report ----


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--traces", help="AgentX traces.jsonl (default: looked up under the study's HF caches)")
    ap.add_argument("--pool-gib", type=float, help="usable pool GiB for the capacity class (default: master log)")
    ap.add_argument("--ctx-log", action="append", help="ctx worker log (repeatable; default logs/*prefill*.out)")
    ap.add_argument("--master-log", help="Mooncake master log (default logs/*mooncake-master*.out)")
    args = ap.parse_args()
    client, ctx_logs, master_log, traces = find_inputs(args.run_dir, args)
    out = print

    rows = read_client(client)
    window = [r for r in rows if r.phase == "profiling"] or rows
    ta, tb = min(r.s for r in window), max(r.s for r in window)
    n = len(window)
    out(f"# pool ledger: {args.run_dir}")
    out(f"client {client}: {len(rows)} requests, {n} in the profiling window ({(tb - ta) / 60:.1f} min)")

    if traces and os.path.exists(traces):
        stats = trace_ideal(rows, traces)
        ideal = f"trace-exact ({traces}; mapped {stats['mapped']}, unmapped {stats['unmapped']})"
    else:
        prev_prompt_ideal(rows)
        ideal = "APPROXIMATE: previous-prompt ideal (no traces.jsonl found; pass --traces)"
    for r in rows:
        if r.mu is None:  # unmapped: count at the observed value, no loss
            r.mu = r.fa = r.ca
    pool_gib, evictions = read_master(master_log)
    pool_gib = args.pool_gib or pool_gib or 2662.0
    out(f"ideal: {ideal}")
    out(f"pool usable {pool_gib:.0f} GiB (capacity class); master {master_log}; "
        f"{len(evictions)} eviction batches, first {_clock(evictions[0]) if evictions else '-'}")

    # 1. ledger
    lost = lru_lost(rows, pool_gib)
    total = collections.Counter()
    cls_tok, cls_n = collections.Counter(), collections.Counter()
    for r in window:
        total["U"] += r.isl - r.ca
        total["mu"] += r.isl - r.mu
        total["fa"] += r.isl - r.fa
        total["struct"] += r.fa - r.mu
        total["bonus"] += max(0, r.ca - r.mu)
        c = classify(r, lost)
        if c is not None:
            cls_tok[c] += r.mu - r.ca
            cls_n[c] += 1
    loss = sum(cls_tok.values())
    out("\n## 1. Ledger (tokens per request in the window)")
    out(f"U observed (ISL - cached) {total['U'] / n:8.0f}")
    out(f"Muse ideal U              {total['mu'] / n:8.0f}")
    out(f"FA-only (GLM-like) ideal  {total['fa'] / n:8.0f}   structural Muse cost {total['struct'] / n:.0f}")
    out(f"loss vs Muse ideal        {loss / n:8.0f}   cross-trace bonus -{total['bonus'] / n:.0f}   "
        f"check ideal + loss - bonus = {(total['mu'] + loss - total['bonus']) / n:.0f}")
    out(f"{'class':84s} {'n':>6s} {'tok/req':>8s} {'mean':>8s}")
    for c in sorted(cls_tok):
        out(f"{c:84s} {cls_n[c]:6d} {cls_tok[c] / n:8.0f} {cls_tok[c] / cls_n[c]:8.0f}")
    neu_tok = sum(v for k, v in cls_tok.items() if k.startswith(("L1", "L2c", "L2d")))
    out(f"{'newest end unusable (L1 + L2c + L2d)':84s} {'':6s} {neu_tok / n:8.0f}")

    # 2. NEU vs gap
    first_evict = evictions[0] if evictions else float("inf")
    out("\n## 2. Newest end unusable (NEU) by gap T = start - previous ctx end (continuation turns, previous prompt "
        "a full prefix)")
    plateau = collections.Counter()
    for era in ("window", "before the first eviction"):
        tab = collections.defaultdict(collections.Counter)
        for r in window:
            if not continuation(r) or (era != "window" and r.s >= first_evict):
                continue
            gap = r.s - r.prev.done
            state = neu_state(r)
            tab[gap_bin(gap)][state] += 1
            tab[gap_bin(gap)]["n"] += 1
            if era == "window" and PLATEAU[0] <= gap < PLATEAU[1]:
                plateau["n"] += 1
                plateau["neu"] += state != "ok"
        out(f"{era}: T bin, n, NEU %, older-end used %, full loss %")
        lo = 0
        for b in GAP_BINS:
            t = tab.get(b)
            if t:
                hi = f"{b:.0f}" if b != float("inf") else "inf"
                out(f"  [{lo:5.0f},{hi:>5s}) n {t['n']:6d}  NEU {100 * (t['n'] - t['ok']) / t['n']:5.1f}  "
                    f"older {100 * t['older'] / t['n']:5.1f}  full {100 * t['full'] / t['n']:5.1f}")
            lo = b

    # 3. server counters
    counters, req_lines, save, gc = read_ctx(ctx_logs, ta, tb)
    hours = max(1e-9, (tb - ta) / 3600)
    out(f"\n## 3. Server counters in the window ({len(ctx_logs)} ctx log(s))")
    cos_total = counters["cos_pages"] + counters["cos_dropped"]
    cos_drop = counters["cos_dropped"] / cos_total if cos_total else None
    out(f"copy-on-save: {counters['cos_pages']} pages copied, {counters['cos_dropped']} dropped "
        f"({100 * cos_drop:.2f} %)" if cos_drop is not None else "copy-on-save: no counter lines")
    lk = counters["lk_lookups"]
    if lk:
        out("lookups: " + ", ".join(f"{k} {counters['lk_' + k]} ({100 * counters['lk_' + k] / lk:.1f} %)"
                                    for k in ("full", "rewound", "recovered", "window_miss", "fa_miss"))
            + f" of {lk} ({lk / hours:.0f}/h)")
    out(f"endpoint GC: queued {counters['gc_queued']}, removed {counters['gc_removed']}, "
        f"refused {counters['gc_refused']}")
    put = counters["put_written"] + counters["put_present"]
    if put:
        out(f"save thread: {counters['put_written']} pages written, {counters['put_present']} already stored "
            f"({100 * counters['put_present'] / put:.1f} % of the pages that reached the put)")

    # 4. ledger lines
    out("\n## 4. Measured causes (ledger lines)")
    if not req_lines:
        out("no ledger lines in the ctx logs (a run before s8gb300): causes are the inference of sections 1-2")
        cause_tok = None
    else:
        shift = ledger_clock_offset(rows, req_lines, save, gc)
        if shift:
            out(f"ledger stamps shifted by {-shift:+.2f} s onto the client clock (median line t - client first token; "
                "the ctx node's clock differs from the client node's)")
        joined, agree = join_server(rows, req_lines)
        out(f"ledger lines: req {len(req_lines)}, save {len(save)}, gc owners {len(gc)}; joined to client rows "
            f"{joined} ({100 * joined / max(1, len(req_lines)):.1f} %), resume == client cached in "
            f"{100 * agree / max(1, joined):.1f} % of them")
        reasons = collections.Counter(line.get("reason") for line in req_lines)
        out("server lookup reason: " + ", ".join(f"{k} {v}" for k, v in reasons.most_common()))
        per_rank(req_lines, counters, ta, tb, out)
        resumed_from = collections.defaultdict(list)
        for line in req_lines:
            if line.get("resume_hash", "-") != "-":
                resumed_from[line["resume_hash"]].append(line.get("req"))
        cause_tok, cause_n = collections.Counter(), collections.Counter()
        by_gap = collections.defaultdict(collections.Counter)
        for r in window:
            if not continuation(r) or neu_state(r) == "ok":
                continue
            c = cause_of(r, save, gc, resumed_from, evictions)
            cause_tok[c] += r.mu - r.ca
            cause_n[c] += 1
            by_gap[gap_bin(r.s - r.prev.done)][c] += 1
        neu_all = sum(cause_tok.values())
        out(f"{'cause of a newest-end-unusable turn':18s} {'n':>6s} {'tok/req':>8s} {'share':>7s}")
        for c in CAUSES:
            if cause_n[c]:
                out(f"{c:18s} {cause_n[c]:6d} {cause_tok[c] / n:8.0f} {100 * cause_tok[c] / max(1, neu_all):6.1f}%")
        out("NEU turns per cause by gap:")
        out(f"  {'T bin':13s} " + " ".join(f"{c:>13s}" for c in CAUSES))
        lo = 0
        for b in GAP_BINS:
            t = by_gap.get(b)
            if t:
                hi = f"{b:.0f}" if b != float("inf") else "inf"
                out(f"  [{lo:5.0f},{hi:>5s}) " + " ".join(f"{t[c]:13d}" for c in CAUSES))
            lo = b
        ring = sum(cause_tok[c] for c in H1_CAUSES)
        known = neu_all - cause_tok["unjoined"]
        if known:
            share = {c: 100 * cause_tok[c] / known for c in CAUSES}
            out(f"VERDICT newest end unusable: copy-on-save ring {100 * ring / known:.1f} % of its tokens; "
                f"second mechanism {100 * (known - ring) / known:.1f} % (unexplained {share['unexplained']:.1f} %, "
                f"gc_removed {share['gc_removed']:.1f} %, evicted? {share['evicted?']:.1f} %)")

    # 5. pass lines
    out("\n## 5. Pass lines (final-b, POOL_DEEPDIVE 7.2)")
    if cos_drop is not None:
        out(f"{'PASS' if cos_drop < 0.01 else 'FAIL'}  copy-on-save drops {100 * cos_drop:.2f} % (< 1 %)")
    if plateau["n"]:
        rate = plateau["neu"] / plateau["n"]
        verdict = "PASS" if rate < 0.05 else ("FAIL second cause" if rate > 0.20 else "FAIL")
        out(f"{verdict}  NEU plateau (T 40-600 s) {100 * rate:.1f} % of {plateau['n']} turns (< 5 % pass; > 20 %: a "
            "second, non-ring mechanism)")
    out(f"{'PASS' if loss / n < 2000 else 'FAIL'}  loss vs ideal {loss / n:.0f} tok/req (< 2,000)")
    cap = sum(v for k, v in cls_tok.items() if k.startswith("L2a")) / n
    out(f"{'PASS' if cap < 300 else 'FAIL'}  capacity class {cap:.0f} tok/req (< 300)")
    if ideal.startswith("APPROXIMATE"):
        out("(ideal approximate: pass lines on the loss are indicative only)")


def per_rank(req_lines, counters, ta, tb, out):
    """Per ctx rank, the requests that finished in the window: count, computed tokens (placement balance), local-prefix
    re-listings (local match, no pool tokens), master probes per request (code s8gb300-sys: probes=) and full-attention
    pages the save dedupe left out (skipped=); and the master lookups each rank's stats lines counted."""
    rows = collections.defaultdict(lambda: collections.Counter())
    probes = collections.defaultdict(list)
    for line in req_lines:
        if not ta <= float(line.get("t", 0)) <= tb:
            continue
        rank = line.get("rank")
        row = rows[rank]
        row["n"] += 1
        row["computed"] += max(0, int(line.get("computed", 0)))
        if int(line.get("local", 0)) > 0 and int(line.get("pool", 0)) == 0:
            row["relist"] += 1
            row["relist_tok"] += int(line["local"])
        if "probes" in line:
            probes[rank].append(int(line["probes"]))
        row["skipped"] += int(line.get("skipped", 0))
    if not rows:
        return
    ranks = sorted(rows, key=lambda r: int(r))
    out("per rank (requests finished in the window):")
    out(f"  {'rank':>4s} {'n':>6s} {'computed':>11s} {'local only':>10s} {'probes/req':>10s} {'max':>4s} "
        f"{'lookups/req':>11s} {'skipped':>9s}")
    for rank in ranks:
        row, p = rows[rank], sorted(probes[rank])
        mean = f"{sum(p) / len(p):10.2f}" if p else f"{'-':>10s}"
        top = f"{p[-1]:4d}" if p else f"{'-':>4s}"
        lookups = counters.get(f"lk_rank{rank}", 0)
        out(f"  {rank:>4s} {row['n']:6d} {row['computed']:11d} {row['relist']:10d} {mean} {top} "
            f"{lookups / max(1, row['n']):11.2f} {row['skipped']:9d}")
    computed = [rows[r]["computed"] for r in ranks]
    total_n = sum(rows[r]["n"] for r in ranks)
    relist = sum(rows[r]["relist"] for r in ranks)
    out(f"computed tokens max / mean over ranks {max(computed) / max(1, sum(computed) / len(computed)):.2f}; "
        f"local-only requests (local > 0, pool 0: the local prefix is listed again) {relist} "
        f"({100 * relist / max(1, total_n):.1f} %), mean local {sum(rows[r]['relist_tok'] for r in ranks) / max(1, relist):.0f} tok")


def _clock(t):
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%H:%M:%S UTC")


if __name__ == "__main__":
    main()
