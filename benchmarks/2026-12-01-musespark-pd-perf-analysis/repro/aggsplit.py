#!/usr/bin/env python3
"""aggsplit.py [WIN=3600] < diag of one engine: the timed hour of chip 0x0x0_TC0 split by program duration.

Works on the aggregated engine, the P/D prefill and the P/D decode alike (program names differ between images and
batch shapes; durations do not): a program of 40 ms or more is a prefill forward, one of 2 to 40 ms a decode step
(verify forward), under 2 ms a small program (draft, relay, sampling). Also prints the step-time histogram, the
scheduler's batch lines (requests decoding, prefill batch size, queue) and the cycle per decode step by the number
of requests decoding, from the "Decode batch" lines' token rate.
"""
import re, sys, collections
WIN = float(sys.argv[1]) if len(sys.argv) > 1 else 3600.0
S = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesStart')
D = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesComplete\(')
P = re.compile(r' (\d\d):(\d\d):(\d\d) TP0[ \]].*Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+).*?#running-req: (\d+), #queue-req: (\d+)')
B = re.compile(r' (\d\d):(\d\d):(\d\d) TP0[ \]].*Decode batch, #running-req: (\d+),.*?accept len: ([\d.]+).*?gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)')
starts = collections.deque(); prev = None; runs = []; pb = []; db = []
for l in sys.stdin:
    if l[0] == 'I':
        m = S.match(l)
        if m: starts.append(int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])); continue
        m = D.match(l)
        if m and starts:
            t = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]); s = starts.popleft()
            a = s if prev is None else max(s, prev); prev = t; runs.append((a, t))
        continue
    m = P.search(l)
    if m: pb.append((int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]),) + tuple(int(x) for x in m.groups()[3:])); continue
    m = B.search(l)
    if m: db.append((int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]), int(m[4]), float(m[5]), float(m[6]), int(m[7])))
last = (max([p[0] for p in pb] + [d[0] for d in db]) if (pb or db) else max(b for a, b in runs)) - 15; t1 = last; t0 = t1 - WIN
runs = [(a, b) for a, b in runs if t0 <= b <= t1]
cls = lambda d: 'prefill forward (>= 40 ms)' if d >= 0.040 else ('decode step (2 to 40 ms)' if d >= 0.002 else 'small (< 2 ms)')
tot = collections.Counter(); cnt = collections.Counter(); hist = collections.Counter(); hs = collections.Counter(); busy = 0.0
edges = [0.002, 0.005, 0.006, 0.007, 0.008, 0.009, 0.010, 0.012, 0.015, 0.020, 0.040]
gaps = collections.Counter(); pe = None; pf = []
for a, b in runs:
    d = b - a; c = cls(d); tot[c] += d; cnt[c] += 1; busy += d
    if c.startswith('decode'):
        for lo, hi in zip(edges, edges[1:]):
            if lo <= d < hi: hist[(lo, hi)] += 1; hs[(lo, hi)] += d; break
    elif c.startswith('prefill'): pf.append(d)
    if pe is not None:
        g = a - pe
        if g > 0.001: gaps['> 1 ms'] += g
        if g > 0.020: gaps['> 20 ms'] += g
        if g > 0.100: gaps['> 100 ms'] += g
    pe = b
print(f"window {WIN:.0f} s: device busy {100 * busy / WIN:.1f}% ({busy:.0f} s), idle {WIN - busy:.0f} s (in gaps > 1 ms {gaps['> 1 ms']:.0f} s, > 20 ms {gaps['> 20 ms']:.0f} s, > 100 ms {gaps['> 100 ms']:.0f} s)")
for c in ('prefill forward (>= 40 ms)', 'decode step (2 to 40 ms)', 'small (< 2 ms)'):
    if cnt[c]: print(f"  {c:28s} {tot[c]:7.0f} s = {100 * tot[c] / WIN:5.1f}%  n={cnt[c]:8d}  {1000 * tot[c] / cnt[c]:8.2f} ms each  {cnt[c] / WIN:7.2f} per s")
if pf:
    pf.sort(); q = lambda x: pf[min(len(pf) - 1, int(x * len(pf)))]
    print(f"  prefill forwards: p10 {1000 * q(.1):.0f} ms, p50 {1000 * q(.5):.0f}, p90 {1000 * q(.9):.0f}, max {1000 * pf[-1]:.0f}")
print("  decode step time: " + "; ".join(f"{1000 * lo:.0f}-{1000 * hi:.0f} ms n={hist[(lo, hi)]} ({hs[(lo, hi)]:.0f} s)" for lo, hi in zip(edges, edges[1:]) if hist[(lo, hi)]))
pbw = [p for p in pb if t0 <= p[0] <= t1]; dbw = [d for d in db if t0 <= d[0] <= t1]
if pbw:
    n = len(pbw); nt = sum(p[2] for p in pbw); ct = sum(p[3] for p in pbw); q = sorted(p[5] for p in pbw)
    print(f"PREFILL batch lines {n} ({n / WIN:.2f} per s): new tokens {nt} ({nt / WIN:.0f} per s, {nt / n:.0f} per batch), cached {ct}, hit {100 * ct / max(ct + nt, 1):.2f}%; waiting at formation mean {sum(q) / n:.1f} p50 {q[n // 2]} p90 {q[int(.9 * n)]}; decoding at formation mean {sum(p[4] for p in pbw) / n:.2f}")
    if tot['prefill forward (>= 40 ms)']: print(f"  prefill device time per new token: {1e6 * tot['prefill forward (>= 40 ms)'] / max(nt, 1):.1f} us engine time = {4e3 * tot['prefill forward (>= 40 ms)'] / max(nt, 1):.3f} chip-ms")
if dbw:
    n = len(dbw); r = sorted(d[1] for d in dbw)
    print(f"DECODE batch lines {n}: decoding mean {sum(r) / n:.2f} p50 {r[n // 2]} p90 {r[int(.9 * n)]} max {r[-1]}; accept {sum(d[2] for d in dbw) / n:.3f}; waiting mean {sum(d[4] for d in dbw) / n:.1f}")
    by = collections.defaultdict(list)
    for d in dbw:
        if d[3] > 0 and d[1] > 0: by[d[1]].append(1000.0 * d[1] * d[2] / d[3])
    print("  cycle per step by requests decoding (median ms over the lines; share of lines): " + "; ".join(f"{k}: {sorted(v)[len(v) // 2]:.2f} ms ({100 * len(v) / n:.0f}%)" for k, v in sorted(by.items()) if len(v) >= 20))
