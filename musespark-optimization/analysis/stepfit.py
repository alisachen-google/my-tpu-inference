#!/usr/bin/env python3
"""Decode step time from the sampled `Decode batch` lines of the saved decode logs.

step (ms per forward) = 1000 x running x accept_len / gen_throughput for each logged line: the line is written
every decode_log_interval forwards, throughput = tokens since the previous line / wall time since the previous
line (metrics_reporter.py at bae77fb4ff), accept_len = accepted tokens per request and forward over the same
interval. `running` is the batch at the moment of the line, so samples are smeared over neighbouring counts.

  python3 stepfit.py <dir with *.d.txt.gz> [more dirs] --runs runs.json
"""
import argparse
import collections
import datetime
import glob
import gzip
import json
import os
import re
import statistics as st

RX = re.compile(
    r"\[(\d+-\d+-\d+ \d+:\d+:\d+) (\w+)\] Decode batch, #running-req: (\d+), #full token: (\d+), full token usage: ([0-9.]+),"
    r".*?accept len: ([0-9.]+),.*?pre-allocated usage: ([0-9.]+), #prealloc-req: (\d+), #transfer-req: (\d+),"
    r".*?gen throughput \(token/s\): ([0-9.]+), #queue-req: (\d+)"
)

# megakernel v2 + KV write, device ms, Anvil sweeps/20261204-101425-4b35 (plan 0 = as served).
# rows bucket -> (requests in the bucket when full, ms at 32K, 131K, 262K of context per request)
MK = {8: (2, 5.197, 5.477, 5.915), 16: (4, 6.970, 7.567, 8.208), 24: (6, 9.145, 10.156, 11.491),
      32: (8, 10.326, 11.477, 12.908), 48: (12, 13.023, 14.923, 17.347), 64: (16, 14.579, 16.819, 19.775)}


def bucket(n):
    """Rows bucket of n running requests (4 rows each), as the `Muse megakernel built` lines show."""
    rows = 4 * n
    for r in (8, 16, 24, 32, 48, 64):
        if rows <= r:
            return r
    return 64


def mk_ms(n, ctx):
    """Megakernel device ms for n live requests of `ctx` tokens each: zero-context base of the bucket plus a
    per-request context slope, both from the Anvil table (the slope is linear in context there)."""
    r = bucket(n)
    full, a, b, c = MK[r]
    slope = (c - a) / (full * (262144 - 32768))  # ms per token and request
    base = a - full * 32768 * slope
    return base + n * ctx * slope


def load(paths):
    rows = []
    for p in paths:
        job = os.path.basename(p).split(".")[0]
        with gzip.open(p, "rt", errors="replace") as f:
            for line in f:
                m = RX.search(line)
                if not m:
                    continue
                run, acc, thr = int(m.group(3)), float(m.group(6)), float(m.group(10))
                if run < 1 or thr <= 0 or acc <= 0:
                    continue
                ts = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
                rows.append(dict(job=job, ts=ts, n=run, full=int(m.group(4)), usage=float(m.group(5)), acc=acc,
                                 pre=float(m.group(7)), prealloc=int(m.group(8)), transfer=int(m.group(9)), thr=thr,
                                 queue=int(m.group(11)), step=1000.0 * run * acc / thr))
    return rows


def med(v):
    return st.median(v) if v else float("nan")


def ols(xs, y):
    """Least squares with an intercept; xs is a list of columns. Returns coefficients (intercept first)."""
    n, k = len(y), len(xs) + 1
    cols = [[1.0] * n] + [list(c) for c in xs]
    a = [[sum(cols[i][t] * cols[j][t] for t in range(n)) for j in range(k)] for i in range(k)]
    b = [sum(cols[i][t] * y[t] for t in range(n)) for i in range(k)]
    for i in range(k):
        piv = max(range(i, k), key=lambda r: abs(a[r][i]))
        a[i], a[piv] = a[piv], a[i]
        b[i], b[piv] = b[piv], b[i]
        for r in range(i + 1, k):
            f = a[r][i] / a[i][i]
            for c in range(i, k):
                a[r][c] -= f * a[i][c]
            b[r] -= f * b[i]
    x = [0.0] * k
    for i in reversed(range(k)):
        x[i] = (b[i] - sum(a[i][c] * x[c] for c in range(i + 1, k))) / a[i][i]
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--ctx", type=float, default=149000.0, help="context tokens per running request for the megakernel model")
    a = ap.parse_args()
    meta = {r["job"]: r for r in json.load(open(a.runs))}
    paths = sorted({os.path.basename(p): p for d in a.dirs for p in glob.glob(os.path.join(d, "*.d.txt.gz"))}.values())
    rows = load(paths)
    by_job = collections.defaultdict(list)
    for r in rows:
        by_job[r["job"]].append(r)
    # keep the timed hour: the last 3600 s of each log
    keep = []
    print(f"{'job':28s} {'lanes':>5s} {'cap':>3s} {'pool':>4s} {'lines':>5s} {'mean n':>6s} {'acc':>5s}")
    for job, v in sorted(by_job.items(), key=lambda kv: (meta.get(kv[0], {}).get("lanes", 0), kv[0])):
        t1 = max(r["ts"] for r in v)
        w = [r for r in v if r["ts"] > t1 - 3600]
        m = meta.get(job, {})
        for r in w:
            r["lanes"], r["cap"], r["pool"] = m.get("lanes"), m.get("cap"), m.get("pool_gb")
        keep += w
        print(f"{job:28s} {str(m.get('lanes')):>5s} {str(m.get('cap')):>3s} {str(m.get('pool_gb')):>4s} {len(w):5d} {st.mean(r['n'] for r in w):6.2f} {st.mean(r['acc'] for r in w):5.2f}")
    rows = [r for r in keep if r["lanes"] is not None]
    print(f"\nsamples with run metadata: {len(rows)}")

    print(f"\nA. step by running requests, all runs pooled (median ms; megakernel model at {a.ctx / 1000:.0f}K per request)")
    print(f"{'n':>3s} {'rows':>4s} {'samples':>7s} {'step':>6s} {'p25':>6s} {'p75':>6s} {'megak.':>6s} {'rest':>6s} {'rest %':>6s}")
    by_n = collections.defaultdict(list)
    for r in rows:
        by_n[r["n"]].append(r["step"])
    for n in sorted(by_n):
        v = sorted(by_n[n])
        if len(v) < 8:
            continue
        s = med(v)
        mk = mk_ms(n, a.ctx)
        print(f"{n:3d} {bucket(n):4d} {len(v):7d} {s:6.2f} {v[len(v) // 4]:6.2f} {v[3 * len(v) // 4]:6.2f} {mk:6.2f} {s - mk:6.2f} {100 * (s - mk) / s:5.0f}%")

    print("\nB. the same count under different load: median step at n, by lanes (cap 16 runs)")
    lanes = sorted({r["lanes"] for r in rows if r["cap"] == 16})
    print(f"{'n':>3s} " + " ".join(f"{l:>12d}" for l in lanes))
    for n in range(1, 17):
        cells = []
        for l in lanes:
            v = [r["step"] for r in rows if r["n"] == n and r["lanes"] == l and r["cap"] == 16]
            cells.append(f"{med(v):6.2f} ({len(v):3d})" if len(v) >= 5 else f"{'':12s}")
        print(f"{n:3d} " + " ".join(cells))

    print("\nC. within one rows bucket: step = c0 + c1 x n + c2 x transfers + c3 x preallocated + c4 x pool usage (ms)")
    print(f"{'rows':>4s} {'samples':>7s} {'c0':>7s} {'per request':>11s} {'per transfer':>12s} {'per prealloc':>12s} {'per 10% usage':>13s}")
    for rb in (8, 16, 24, 32, 48, 64):
        v = [r for r in rows if bucket(r["n"]) == rb]
        if len(v) < 60:
            continue
        lo, hi = sorted(r["step"] for r in v)[len(v) // 50], sorted(r["step"] for r in v)[-len(v) // 50 - 1]
        v = [r for r in v if lo <= r["step"] <= hi]  # drop the 2% tails
        c = ols([[r["n"] for r in v], [r["transfer"] for r in v], [r["prealloc"] for r in v], [r["usage"] * 10 for r in v]], [r["step"] for r in v])
        print(f"{rb:4d} {len(v):7d} {c[0]:7.2f} {c[1]:11.3f} {c[2]:12.3f} {c[3]:12.3f} {c[4]:13.3f}")

    print("\nD. share of decode wall time by rows bucket (each sample weighted by its step), per run at cap 16")
    print(f"{'lanes':>5s} {'pool':>4s} " + " ".join(f"{'r' + str(rb):>6s}" for rb in (8, 16, 24, 32, 48, 64)) + f" {'padded rows':>11s}")
    for job, v in sorted(by_job.items(), key=lambda kv: (meta.get(kv[0], {}).get("lanes", 0), kv[0])):
        w = [r for r in v if r.get("lanes") is not None and r["cap"] == 16]
        if not w:
            continue
        tot = sum(r["step"] for r in w)
        sh = [100 * sum(r["step"] for r in w if bucket(r["n"]) == rb) / tot for rb in (8, 16, 24, 32, 48, 64)]
        pad = 100 * sum(r["step"] * (bucket(r["n"]) - 4 * r["n"]) / bucket(r["n"]) for r in w) / tot
        print(f"{w[0]['lanes']:5d} {str(w[0]['pool']):>4s} " + " ".join(f"{x:5.0f}%" for x in sh) + f" {pad:10.0f}%")


if __name__ == "__main__":
    main()
