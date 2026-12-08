#!/usr/bin/env python3
"""pd_trace.py <prefill lines> <decode lines> [duration_s=3600] [rank=TP0]

Breakdown of one P/D run from the servers' diag logs (MUSE_DIAG_LOG=1, SGLANG_SCHED_STAGE_LOG=1), over the
measured window = the last duration_s before the prefill's last batch line (30 s tail dropped).

Prefill: batches, ms per batch, new tokens per batch and per second, queue depth, hit split, and the scheduler
stages in ms per batch (get_next_batch_to_run and process_batch_result are mostly waits for the device forward).
Decode: running requests (mean, share at the cap, share at 8 or fewer), generated tok/s, scheduler stages.
Only one rank's lines are read. Times have 1 s resolution, so per-batch values are window averages.
"""
import collections
import re
import sys

pf, df = sys.argv[1], sys.argv[2]
dur = int(sys.argv[3]) if len(sys.argv) > 3 else 3600
rank = sys.argv[4] if len(sys.argv) > 4 else "TP0"
T = re.compile(r"\[\d+-\d+-(\d+) (\d+):(\d+):(\d+) %s(?: [A-Z]+\d+)*\]" % rank)
PB = re.compile(
    r"Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), #hbm-hit-token: (\d+), "
    r"#host-hit-token: (\d+).*?#queue-req: (\d+)"
)
DB = re.compile(r"Decode batch, #running-req: (\d+),.*?gen throughput \(token/s\): ([\d.]+)")
ST = re.compile(r"SCHEDSTAGE (.*)")


def ts(m):
    return ((int(m[1]) * 24 + int(m[2])) * 60 + int(m[3])) * 60 + int(m[4])


def read(path, pat):
    rows, stages = [], []
    for line in open(path, errors="ignore"):
        m = T.search(line)
        if not m:
            continue
        t = ts(m)
        x = pat.search(line)
        if x:
            rows.append((t, x.groups()))
            continue
        s = ST.search(line)
        if s:
            stages.append((t, {k: int(v) for k, v in (kv.split("=") for kv in s[1].split())}))
    return rows, stages


def stage_table(stages, t0, t1, per, unit):
    tot = collections.Counter()
    for t, d in stages:
        if t0 <= t <= t1:
            tot.update(d)
    w = tot.pop("window_ms", 0)
    tot.pop("cpu_ms", None)
    idle = tot.pop("idle_ms", 0)
    if not w:
        return
    print(f"  stages over {w / 1000:.0f} s of windows (ms per {unit}, share):")
    for k, v in sorted(tot.items(), key=lambda kv: -kv[1]):
        print(f"    {k:26s} {v / per:8.1f} {100 * v / w:5.1f}%")
    if idle:
        print(f"    {'idle_ms':26s} {idle / per:8.1f} {100 * idle / w:5.1f}%")


prows, pst = read(pf, PB)
if not prows:
    sys.exit("no Prefill batch lines for " + rank)
t1 = prows[-1][0] - 30
t0 = t1 - dur
P = [(t, [int(x) for x in g]) for t, g in prows if t0 <= t <= t1]
span = max(1, P[-1][0] - P[0][0])
nb = len(P)
new = sum(g[1] for _, g in P)
cached = sum(g[2] for _, g in P)
host = sum(g[4] for _, g in P)
seqs = sum(g[0] for _, g in P)
q = sum(g[5] for _, g in P) / nb
full = sum(1 for _, g in P if g[1] >= 8000)
print(f"PREFILL {rank}: window {span} s, {nb} batches, {1000 * span / nb:.0f} ms per batch, {nb / span:.2f} batches/s")
print(
    f"  new tokens {new / nb:.0f} per batch ({100 * full / nb:.0f}% of batches at 8,000+), {new / span:.0f} new tok/s, "
    f"new requests {seqs / span:.2f}/s, queue {q:.1f}"
)
print(
    f"  cached {cached / max(seqs, 1):.0f} tokens per new request, hit rate {cached / max(new + cached, 1):.4f}, "
    f"host share of hits {host / max(cached, 1):.2f}"
)
stage_table(pst, t0, t1, nb, "batch")

drows, dst = read(df, DB)
D = [(t, int(g[0]), float(g[1])) for t, g in drows if t0 <= t <= t1 and int(g[0]) > 0]
if D:
    n = len(D)
    run = [r for _, r, _ in D]
    cap = max(run)
    hist = collections.Counter(run)
    print(
        f"DECODE {rank}: {n} log lines, running mean {sum(run) / n:.1f}, at {cap} (cap) {100 * hist[cap] / n:.0f}%, "
        f"13+ {100 * sum(v for k, v in hist.items() if k >= 13) / n:.0f}%, 8 or fewer "
        f"{100 * sum(v for k, v in hist.items() if k <= 8) / n:.0f}%, gen {sum(g for _, _, g in D) / n:.0f} tok/s (mean of lines)"
    )
    dspan = max(1, D[-1][0] - D[0][0])
    stage_table(dst, t0, t1, dspan, "second")
else:
    print("DECODE: no Decode batch lines in the window")
