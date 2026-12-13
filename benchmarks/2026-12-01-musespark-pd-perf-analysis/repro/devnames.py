#!/usr/bin/env python3
"""devnames.py T0 T1 [timeline_seconds=0] < diag: device programs of chip 0x0x0_TC0 between T0 and T1 (seconds of day).

Prints every distinct program name (digits kept) with count, total and mean duration, and optionally a timeline of
the first `timeline_seconds` seconds with the scheduler's Prefill batch / Decode batch lines interleaved.
"""
import re, sys, collections
T0, T1 = float(sys.argv[1]), float(sys.argv[2])
TL = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
S = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesStart')
D = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesComplete\(([^)]*)\)')
B = re.compile(r'\[\d+-\d+-\d+ (\d\d):(\d\d):(\d\d) TP0\] ((?:Prefill|Decode) batch,.*)')
starts = collections.deque(); prev = None
cnt = collections.Counter(); tot = collections.Counter(); events = []
for l in sys.stdin:
    if l[0] == 'I':
        m = S.match(l)
        if m:
            starts.append(int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])); continue
        m = D.match(l)
        if m and starts:
            t = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]); s = starts.popleft()
            a = s if prev is None else max(s, prev); prev = t
            if T0 <= t <= T1:
                cnt[m[4]] += 1; tot[m[4]] += t - a
                if t - T0 <= TL: events.append((a, 'P', t - a, m[4]))
            elif t > T1 + 5:
                break
        continue
    m = B.search(l)
    if m:
        t = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
        if T0 <= t <= T0 + TL: events.append((t + 0.999, 'L', 0, m[4][:150]))
print(f"window {T1 - T0:.0f} s; programs {sum(cnt.values())}; device busy {sum(tot.values()):.1f} s")
for n, s in tot.most_common(40):
    print(f"  {s:9.2f} s  n={cnt[n]:8d}  {1000 * s / cnt[n]:8.3f} ms  {n[:130]}")
if TL:
    print("--- timeline")
    for a, k, d, n in sorted(events):
        if k == 'L': print(f"{a - T0:9.3f}  LOG  {n}")
        elif d >= 0.002: print(f"{a - T0:9.3f}  {1000 * d:8.2f} ms  {n[:110]}")
