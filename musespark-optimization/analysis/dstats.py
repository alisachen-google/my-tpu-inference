#!/usr/bin/env python3
"""Decode pod statistics from the saved server log (`Decode batch` lines, a sample of the steps).

  python3 dstats.py <job>.d.txt.gz [--window 3600] [--cap 16]
"""
import argparse
import collections
import datetime
import gzip
import re
import statistics as st
import sys

RX = re.compile(
    r"\[(\d+-\d+-\d+ \d+:\d+:\d+) (\w+)\] Decode batch, #running-req: (\d+), #full token: (\d+), full token usage: ([0-9.]+),"
    r".*?accept len: ([0-9.]+),.*?pre-allocated usage: ([0-9.]+), #prealloc-req: (\d+), #transfer-req: (\d+),"
    r".*?gen throughput \(token/s\): ([0-9.]+), #queue-req: (\d+)"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--window", type=float, default=3600)
    ap.add_argument("--cap", type=int, default=16)
    a = ap.parse_args()
    rows = []
    op = gzip.open if a.path.endswith(".gz") else open
    with op(a.path, "rt", errors="replace") as f:
        for line in f:
            m = RX.search(line)
            if not m:
                continue
            ts = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
            rows.append(dict(ts=ts, run=int(m.group(3)), usage=float(m.group(5)), acc=float(m.group(6)), pre=float(m.group(7)),
                             prealloc=int(m.group(8)), transfer=int(m.group(9)), thr=float(m.group(10)), queue=int(m.group(11))))
    if not rows:
        sys.exit("no Decode batch lines")
    t1 = rows[-1]["ts"]
    w = [r for r in rows if t1 - a.window < r["ts"] <= t1]
    n = len(w)
    print(f"{a.path.split('/')[-1]}: {len(rows)} lines, {n} in the last {a.window:.0f} s")
    run = [r["run"] for r in w]
    print(f"  running requests per logged step: mean {st.mean(run):.2f}, median {st.median(run)}, at cap ({a.cap}) {100*sum(1 for x in run if x >= a.cap)/n:.1f}%, >= cap-2 {100*sum(1 for x in run if x >= a.cap-2)/n:.1f}%, <= 4 {100*sum(1 for x in run if x <= 4)/n:.1f}%")
    c = collections.Counter(min(x // 4 * 4, 16) for x in run)
    print("  histogram of running (bins of 4):", ", ".join(f"{k}-{k+3}: {100*v/n:.0f}%" for k, v in sorted(c.items())))
    print(f"  gen throughput per logged step: mean {st.mean(r['thr'] for r in w):.0f} tok/s, median {st.median([r['thr'] for r in w]):.0f}; at cap: {st.mean([r['thr'] for r in w if r['run'] >= a.cap] or [0]):.0f}")
    print(f"  decode waiting queue: mean {st.mean(r['queue'] for r in w):.2f}, share of samples with queue>0 {100*sum(1 for r in w if r['queue']>0)/n:.1f}%, mean when >0 {st.mean([r['queue'] for r in w if r['queue']>0] or [0]):.1f}")
    print(f"  in transfer: mean {st.mean(r['transfer'] for r in w):.1f}; pre-allocated: mean {st.mean(r['prealloc'] for r in w):.1f}; pre-allocated usage mean {st.mean(r['pre'] for r in w):.2f}")
    print(f"  full KV pool usage: mean {st.mean(r['usage'] for r in w):.2f}, p90 {sorted(r['usage'] for r in w)[int(.9*(n-1))]:.2f}, max {max(r['usage'] for r in w):.2f}; accept len mean {st.mean(r['acc'] for r in w):.2f}")
    # throughput by running count
    by = collections.defaultdict(list)
    for r in w:
        by[r["run"]].append(r["thr"])
    print("  gen tok/s by running requests:", ", ".join(f"{k}: {st.median(v):.0f} (n={len(v)})" for k, v in sorted(by.items()) if len(v) >= 5))


if __name__ == "__main__":
    main()
