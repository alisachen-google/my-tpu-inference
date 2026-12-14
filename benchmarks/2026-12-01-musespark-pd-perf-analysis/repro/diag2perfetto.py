#!/usr/bin/env python3
"""diag2perfetto.py <one-device exe file> <out.json.gz> [seconds=60] [end offset s=120] [label]

Perfetto (Chrome trace JSON) of one engine's chip 0 from its device log, for a window of the timed hour. The cdk
Perfetto link of these runs covers only start-up, because the device log of the timed hour goes to the diag file.
Input: lines "HH:MM:SS.ffffff Start" / "HH:MM:SS.ffffff Complete <program>" (see repro/dec_gaps.py). Tracks: the
programs on the device, and the idle gaps between them ("host gap"), named by the programs before and after.
Open the output at ui.perfetto.dev."""
import sys, gzip, json, re, collections
src, out = sys.argv[1], sys.argv[2]; dur = float(sys.argv[3]) if len(sys.argv) > 3 else 60.0
off = float(sys.argv[4]) if len(sys.argv) > 4 else 120.0; label = sys.argv[5] if len(sys.argv) > 5 else 'engine'
fam = lambda n: re.sub(r'_L\d+C\d+_', '_', re.sub(r'_L\d+_split\d+', '', n))[:48]
day = [0, None]
def tsec(s):
    h, m, r = s.split(':'); t = int(h) * 3600 + int(m) * 60 + float(r)
    if day[1] is not None and t < day[1] - 43200: day[0] += 86400
    day[1] = t; return t + day[0]
starts = collections.deque(); prev = None; ev = []
for line in open(src, errors='ignore'):
    p = line.split()
    if len(p) < 2: continue
    try: t = tsec(p[0])
    except ValueError: continue
    if p[1] == 'Start': starts.append(t)
    elif p[1] == 'Complete' and starts:
        s = starts.popleft(); b = max(s, prev) if prev is not None else s; ev.append((b, t, fam(p[2]) if len(p) > 2 else '?')); prev = t
t1 = ev[-1][1] - off; t0 = t1 - dur; ev = [e for e in ev if t0 <= e[0] and e[1] <= t1]
us = lambda t: round((t - t0) * 1e6, 1)
tr = [{'ph': 'M', 'pid': 1, 'name': 'process_name', 'args': {'name': label + ' chip 0x0x0_TC0'}},
      {'ph': 'M', 'pid': 1, 'tid': 1, 'name': 'thread_name', 'args': {'name': 'device programs'}},
      {'ph': 'M', 'pid': 1, 'tid': 2, 'name': 'thread_name', 'args': {'name': 'device idle (host gap)'}}]
busy = gap = 0.0
for i, (b, e, n) in enumerate(ev):
    tr.append({'ph': 'X', 'pid': 1, 'tid': 1, 'name': n, 'ts': us(b), 'dur': round((e - b) * 1e6, 1)}); busy += e - b
    if i + 1 < len(ev):
        g = ev[i + 1][0] - e
        if g >= 0.0002:
            tr.append({'ph': 'X', 'pid': 1, 'tid': 2, 'name': 'idle %s -> %s' % (n, ev[i + 1][2]), 'ts': us(e), 'dur': round(g * 1e6, 1)}); gap += g
gzip.open(out, 'wt').write(json.dumps({'traceEvents': tr, 'displayTimeUnit': 'ms'}))
print('%s: %d programs in %.0f s, busy %.1f%%, idle in gaps >= 0.2 ms %.1f%%' % (out, len(ev), dur, 100 * busy / dur, 100 * gap / dur))
