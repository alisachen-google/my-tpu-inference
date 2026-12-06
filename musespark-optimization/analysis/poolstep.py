#!/usr/bin/env python3
"""Decode step at the cap against the state of the decode's KV pool, from the sampled `Decode batch` lines.

Reads the saved decode logs (`<job>.d.txt.gz`) and the lines read back from Cloud Logging (`<job>.d.cl.txt.gz`,
same text behind a timestamp). Step per line as in stepfit.py: 1000 x running x accept_len / gen_throughput; one
line covers `decode_log_interval` forwards, so a line shows the mean step of that interval, not one forward.

  python3 poolstep.py <dir> [more dirs] --runs runs-2026-12-06.json [--min-lanes 40]

runs.json: list of {"job", "lanes", "cap", "pool_gb", "tag"}; only listed jobs are used.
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
    r"(?: #retracted-req: (\d+),)?.*?gen throughput \(token/s\): ([0-9.]+), #queue-req: (\d+)"
)
FX = re.compile(
    r"\[(\d+-\d+-\d+ \d+:\d+:\d+) (\w+)\] KV free fence over (\d+)s: pages held (\d+), freed idle (\d+), freed past "
    r"write horizon (\d+), borrowed (\d+), held now (\d+); non-forward pool allocations (\d+), device syncs (\d+) "
    r"\(([0-9.]+) per allocation, ([0-9.]+) ms\)"
)


def ts(s):
    return datetime.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp()


def load(path):
    rows, fence = [], []
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            m = RX.search(line)
            if m:
                run, acc, thr = int(m.group(3)), float(m.group(6)), float(m.group(11))
                if run < 1 or thr <= 0 or acc <= 0:
                    continue
                rows.append(dict(ts=ts(m.group(1)), n=run, usage=float(m.group(5)), acc=acc, pre=float(m.group(7)),
                                 prealloc=int(m.group(8)), transfer=int(m.group(9)),
                                 retracted=int(m.group(10)) if m.group(10) else None, thr=thr, queue=int(m.group(12)),
                                 step=1000.0 * run * acc / thr))
                continue
            m = FX.search(line)
            if m:
                fence.append(dict(ts=ts(m.group(1)), rank=m.group(2), win=int(m.group(3)), held=int(m.group(4)),
                                  idle=int(m.group(5)), past=int(m.group(6)), borrowed=int(m.group(7)),
                                  allocs=int(m.group(9)), syncs=int(m.group(10)), sync_ms=float(m.group(12))))
    return rows, fence


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def band(rows, key, edges, labels, title):
    print(f"\n{title}")
    print(f"{'band':>14s} {'lines':>6s} {'p50':>6s} {'p75':>6s} {'p90':>6s} {'p99':>6s} {'over 32 ms':>10s}")
    for (lo, hi), lab in zip(edges, labels):
        v = [r["step"] for r in rows if lo <= r[key] < hi]
        if len(v) < 10:
            print(f"{lab:>14s} {len(v):6d}")
            continue
        over = 100 * sum(1 for x in v if x > 32) / len(v)
        print(f"{lab:>14s} {len(v):6d} {pct(v, .5):6.2f} {pct(v, .75):6.2f} {pct(v, .9):6.2f} {pct(v, .99):6.2f} {over:9.0f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--min-lanes", type=int, default=40)
    a = ap.parse_args()
    meta = {r["job"]: r for r in json.load(open(a.runs))}
    paths = collections.defaultdict(list)
    for d in a.dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.d.txt.gz"))) + sorted(glob.glob(os.path.join(d, "*.d.cl.txt.gz"))):
            job = os.path.basename(p).split(".")[0]
            if job in meta:
                paths[job].append(p)
    data, fences = {}, {}
    for job, cands in paths.items():
        # a Cloud Logging copy (every line) wins over a tailed copy (about one line in eight)
        cands.sort(key=lambda p: p.endswith(".d.cl.txt.gz"), reverse=True)
        rows, fence = [], []
        for p in cands:
            try:
                rows, fence = load(p)
            except EOFError:  # a file still being written
                rows, fence = [], []
            if rows:
                break
        if not rows:
            continue
        t1 = max(r["ts"] for r in rows)
        data[job] = [r for r in rows if r["ts"] > t1 - 3600]  # the timed hour
        fences[job] = [f for f in fence if t1 - 3600 < f["ts"] <= t1 + 60]
    order = sorted(data, key=lambda j: (meta[j]["cap"], meta[j]["lanes"], meta[j].get("tag", ""), j))

    print("A. per run, lines with the batch at the cap (step in ms; one line = mean of one log interval)")
    print(f"{'job':26s} {'lanes':>5s} {'cap':>3s} {'tag':>6s} {'lines':>5s} {'mean n':>6s} {'at cap':>6s} {'p50':>6s} {'p75':>6s} {'p90':>6s} "
          f"{'p99':>6s} {'>32ms':>5s} {'usage':>5s} {'transfer':>8s} {'queue>0':>7s} {'retract':>7s}")
    for job in order:
        m, rows = meta[job], data[job]
        cap = [r for r in rows if r["n"] >= m["cap"]]
        if not cap:
            continue
        v = [r["step"] for r in cap]
        ret = [r["retracted"] for r in rows if r["retracted"] is not None]
        print(f"{job:26s} {m['lanes']:5d} {m['cap']:3d} {m.get('tag', ''):>6s} {len(rows):5d} {st.mean(r['n'] for r in rows):6.2f} "
              f"{100 * len(cap) / len(rows):5.0f}% {pct(v, .5):6.2f} {pct(v, .75):6.2f} {pct(v, .9):6.2f} {pct(v, .99):6.2f} "
              f"{100 * sum(1 for x in v if x > 32) / len(v):4.0f}% {st.mean(r['usage'] for r in rows):5.2f} "
              f"{st.mean(r['transfer'] for r in rows):8.1f} {100 * sum(1 for r in rows if r['queue'] > 0) / len(rows):6.0f}% "
              f"{(str(max(ret)) if ret else 'n/a'):>7s}")

    pool = [r for j in order for r in data[j] if meta[j]["cap"] == 16 and meta[j]["lanes"] >= a.min_lanes and r["n"] >= 16]
    jobs = [j for j in order if meta[j]["cap"] == 16 and meta[j]["lanes"] >= a.min_lanes]
    print(f"\nB. lines at 16 running requests pooled over {len(jobs)} runs at {a.min_lanes}+ lanes, cap 16: {len(pool)} lines")
    band(pool, "usage", [(0, .6), (.6, .75), (.75, .9), (.9, 2)], ["under 0.60", "0.60 to 0.75", "0.75 to 0.90", "0.90 and over"],
         "B1. by decode KV pool usage")
    band(pool, "transfer", [(0, 7), (7, 11), (11, 15), (15, 99)], ["0 to 6", "7 to 10", "11 to 14", "15 and over"],
         "B2. by requests in transfer")
    band(pool, "pre", [(0, .15), (.15, .25), (.25, .35), (.35, 2)], ["under 0.15", "0.15 to 0.25", "0.25 to 0.35", "0.35 and over"],
         "B3. by share of the pool pre-allocated for arriving requests")
    band(pool, "queue", [(0, 1), (1, 3), (3, 6), (6, 999)], ["0", "1 to 2", "3 to 5", "6 and over"],
         "B4. by decode queue length")

    print("\nC. step at 16 requests by pool usage, per run (p90 ms, lines)")
    print(f"{'job':26s} {'lanes':>5s} {'tag':>6s} {'under 0.75':>14s} {'0.75 to 0.90':>14s} {'0.90 and over':>14s}")
    for job in jobs:
        cells = []
        for lo, hi in ((0, .75), (.75, .9), (.9, 2)):
            v = [r["step"] for r in data[job] if r["n"] >= 16 and lo <= r["usage"] < hi]
            cells.append(f"{pct(v, .9):6.2f} ({len(v):4d})" if len(v) >= 10 else f"{'':6s} ({len(v):4d})")
        print(f"{job:26s} {meta[job]['lanes']:5d} {meta[job].get('tag', ''):>6s} " + " ".join(f"{c:>14s}" for c in cells))

    print("\nD. KV free fence, sums over the timed hour and all ranks (only where the stats lines were kept)")
    print(f"{'job':26s} {'lanes':>5s} {'tag':>6s} {'lines':>5s} {'pages held':>10s} {'past horizon':>12s} {'borrowed':>8s} {'allocations':>11s} "
          f"{'device syncs':>12s} {'sync ms':>8s}")
    for job in order:
        f = fences.get(job)
        if not f:
            continue
        print(f"{job:26s} {meta[job]['lanes']:5d} {meta[job].get('tag', ''):>6s} {len(f):5d} {sum(x['held'] for x in f):10d} "
              f"{sum(x['past'] for x in f):12d} {sum(x['borrowed'] for x in f):8d} {sum(x['allocs'] for x in f):11d} "
              f"{sum(x['syncs'] for x in f):12d} {sum(x['sync_ms'] for x in f):8.1f}")


if __name__ == "__main__":
    main()
