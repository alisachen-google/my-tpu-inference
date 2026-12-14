#!/usr/bin/env python3
"""pfgaps.py [WIN=3500] < prefill diag: the prefill chips' idle gaps in the timed hour, split by whether requests
were still waiting when the next batch formed (lower bound of "idle with work waiting"; batch lines have 1 s
resolution, so a gap takes the first batch line at or after its end, within 2 s)."""
import re, sys, bisect, collections
WIN = float(sys.argv[1]) if len(sys.argv) > 1 else 3500.0
S = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesStart')
D = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesComplete\(')
P = re.compile(r' (\d\d):(\d\d):(\d\d) TP0[ \]].*Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), #hbm-hit-token: (\d+), #host-hit-token: (\d+).*?#queue-req: (\d+)')
sec = lambda m: int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])
starts = collections.deque(); prev = None; runs = []; pb = []
for l in sys.stdin:
    if l[0] == 'I':
        m = S.match(l)
        if m: starts.append(sec(m)); continue
        m = D.match(l)
        if m and starts:
            t = sec(m); s = starts.popleft(); a = s if prev is None else max(s, prev); prev = t; runs.append((a, t))
        continue
    m = P.search(l)
    if m: pb.append((sec(m), int(m[9]), int(m[8])))
t1 = max(p[0] for p in pb) - 15; t0 = t1 - WIN
fw = [(a, b) for a, b in runs if t0 <= b <= t1 and b - a >= 0.040]
pt = [p[0] for p in pb]
tot = collections.Counter(); n = collections.Counter(); hist = collections.Counter()
for (a0, b0), (a1, b1) in zip(fw, fw[1:]):
    g = a1 - b0
    if g <= 0.005: tot['back to back (gap <= 5 ms)'] += g; n['back to back (gap <= 5 ms)'] += 1; continue
    i = bisect.bisect_left(pt, int(a1))
    if i < len(pb) and pb[i][0] - a1 <= 2:
        q, host = pb[i][1], pb[i][2]
        k = ('requests still waiting' if q > 0 else 'queue empty after the batch') + (', batch loads from host' if host > 0 else ', no host load')
    else: k = 'no batch line'
    tot[k] += g; n[k] += 1
    for lo, hi in ((0.005, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 1), (1, 1e9)):
        if lo < g <= hi: hist[(k.split(',')[0], lo, hi)] += g
busy = sum(b - a for a, b in fw)
print('window %.0f s: forwards %d, busy %.1f%%, mean forward %.0f ms' % (WIN, len(fw), 100 * busy / WIN, 1000 * busy / len(fw)))
for k, v in sorted(tot.items(), key=lambda x: -x[1]):
    print('  %-58s %6.0f s = %5.1f%% of the hour  n=%5d  mean %4.0f ms' % (k, v, 100 * v / WIN, n[k], 1000 * v / max(n[k], 1)))
for k, v in sorted(hist.items()):
    print('    %-28s gaps %g to %g s: %5.0f s' % (k[0], k[1], k[2], v))
