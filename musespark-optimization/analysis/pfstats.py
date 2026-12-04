#!/usr/bin/env python3
"""Per-batch statistics of a P/D prefill pod from its saved server log (one rank's `Prefill batch` lines).

  python3 pfstats.py <job>.p.txt.gz [--rank PP0] [--window 3600] [--tail 0] [--requests N]

The timed hour is taken as the last `window` seconds before the last batch line (minus `tail`).
The launch interval before each batch is new_tokens / "input throughput" of the same line
(metrics_reporter.report_prefill_stats divides the batch's own new tokens by the time since the previous report).
"""
import argparse
import datetime
import gzip
import re
import statistics as st
import sys

RX = re.compile(
    r"\[(\d+-\d+-\d+ \d+:\d+:\d+) (\w+)\] Prefill batch(?: \[\d+\])?, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), "
    r"#hbm-hit-token: (\d+), #host-hit-token: (\d+),.*?#queue-req: (\d+), #pending-token: (\d+),(?: #replay-token: \d+,)?"
    r" #bootstrap-req: (\d+), #inflight-req: (\d+),.*?input throughput \(token/s\): ([0-9.]+)"
)


def load(path, rank):
    rows = []
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", errors="replace") as f:
        for line in f:
            if "Prefill batch" not in line:
                continue
            m = RX.search(line)
            if not m or m.group(2) != rank:
                continue
            ts = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
            new = int(m.group(4))
            thr = float(m.group(12))
            gap = new / thr if thr > 0 and new > 0 else None
            rows.append(dict(ts=ts, seq=int(m.group(3)), new=new, cached=int(m.group(5)), hbm=int(m.group(6)),
                             host=int(m.group(7)), queue=int(m.group(8)), pending=int(m.group(9)),
                             boot=int(m.group(10)), inflight=int(m.group(11)), gap=gap))
    return rows


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * (len(v) - 1)))] if v else float("nan")


def bucket(n):
    return 1024 if n <= 1024 else 2048 if n <= 2048 else 4096 if n <= 4096 else 8192


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--rank", default="PP0")
    ap.add_argument("--window", type=float, default=3600)
    ap.add_argument("--tail", type=float, default=0)
    ap.add_argument("--requests", type=int, default=0)
    ap.add_argument("--idle", type=float, default=1.5, help="a launch interval above this many seconds counts as idle")
    a = ap.parse_args()
    rows = load(a.path, a.rank)
    if not rows:
        sys.exit("no lines")
    t1 = rows[-1]["ts"] - a.tail
    t0 = t1 - a.window
    w = [r for r in rows if t0 < r["ts"] <= t1]
    fmt = lambda t: datetime.datetime.fromtimestamp(t).strftime("%H:%M:%S")
    print(f"{a.path.split('/')[-1]} rank {a.rank}: all lines {len(rows)} ({fmt(rows[0]['ts'])}..{fmt(rows[-1]['ts'])}); window {fmt(t0)}..{fmt(t1)}: {len(w)} batches")
    gaps = [r["gap"] for r in w if r["gap"] is not None]
    nogap = len(w) - len(gaps)
    tot_gap = sum(gaps)
    busy = [g for g in gaps if g <= a.idle]
    idle = sum(g for g in gaps if g > a.idle)
    new = sum(r["new"] for r in w)
    cached = sum(r["cached"] for r in w)
    print(f"  sum of launch intervals {tot_gap:.0f} s of {a.window:.0f} (lines without an interval: {nogap}); idle (intervals > {a.idle} s) {idle:.0f} s = {100*idle/tot_gap:.1f}%")
    print(f"  busy interval: mean {1e3*st.mean(busy):.1f} ms, median {1e3*st.median(busy):.1f}, p10 {1e3*q(busy,.1):.1f}, p90 {1e3*q(busy,.9):.1f}; batches/s while busy {len(busy)/sum(busy):.2f}")
    print(f"  new tokens {new/1e6:.2f}M = {new/a.window:.0f} tok/s over the window, {new/sum(busy):.0f} tok/s while busy; per batch mean {new/len(w):.0f}, median {st.median([r['new'] for r in w]):.0f}")
    print(f"  cached tokens {cached/1e6:.1f}M (hbm {sum(r['hbm'] for r in w)/1e6:.1f}M, host {sum(r['host'] for r in w)/1e6:.1f}M); computed share {100*new/(new+cached):.2f}%")
    if a.requests:
        print(f"  per request ({a.requests}): {new/a.requests:.0f} new tokens, {len(w)/a.requests:.2f} batches, {sum(busy)/a.requests:.3f} busy s")
    # by bucket
    print("  by token bucket of the batch:   batches   share   tokens-share   mean-new   mean-interval-before(ms)   time-share")
    for b in (1024, 2048, 4096, 8192):
        rs = [r for r in w if bucket(r["new"]) == b]
        if not rs:
            continue
        gs = [r["gap"] for r in rs if r["gap"] is not None and r["gap"] <= a.idle]
        print(f"    <= {b:5d}: {len(rs):7d} {100*len(rs)/len(w):6.1f}% {100*sum(r['new'] for r in rs)/new:10.1f}% {st.mean(r['new'] for r in rs):10.0f} {1e3*st.mean(gs) if gs else float('nan'):14.1f} {100*sum(gs)/sum(busy):16.1f}%")
    full = [r for r in w if r["new"] == 4096]
    print(f"  batches with exactly 4096 new tokens: {len(full)} ({100*len(full)/len(w):.1f}%), holding {100*sum(r['new'] for r in full)/new:.1f}% of new tokens")
    # sequences per batch
    import collections
    c = collections.Counter(min(r["seq"], 6) for r in w)
    print("  #new-seq per batch:", ", ".join(f"{k}{'+' if k == 6 else ''}: {100*v/len(w):.1f}%" for k, v in sorted(c.items())))
    cold = [r for r in w if r["cached"] == 0]
    print(f"  batches with no cached token: {len(cold)} ({100*len(cold)/len(w):.1f}%), holding {100*sum(r['new'] for r in cold)/new:.1f}% of new tokens, mean new {st.mean(r['new'] for r in cold):.0f}")
    print(f"  queue at launch: mean {st.mean(r['queue'] for r in w):.2f}, p50 {q([r['queue'] for r in w],.5)}, p90 {q([r['queue'] for r in w],.9)}, share of batches with queue>0 {100*sum(1 for r in w if r['queue']>0)/len(w):.1f}%")
    print(f"  bootstrap queue: mean {st.mean(r['boot'] for r in w):.2f}; inflight (sent to decode, not released): mean {st.mean(r['inflight'] for r in w):.2f}, p90 {q([r['inflight'] for r in w],.9)}")
    print(f"  pending tokens at launch: mean {st.mean(r['pending'] for r in w):.0f}, p50 {q([r['pending'] for r in w],.5)}, p90 {q([r['pending'] for r in w],.9)}")
    under = [r for r in w if r["new"] < 3072 and r["queue"] > 0]
    print(f"  under-filled (< 3072 new tokens) while requests wait in the queue: {len(under)} batches ({100*len(under)/len(w):.1f}%)")


if __name__ == "__main__":
    main()
