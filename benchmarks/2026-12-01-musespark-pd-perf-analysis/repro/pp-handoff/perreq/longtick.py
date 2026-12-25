#!/usr/bin/env python3
"""longtick.py <prefill log gz> <t0> <t1>: ticks of the first stage device that run far longer than a forward; what the host log
shows inside them. Tick = forward launch to next forward launch on 0x0x0_TC0."""
import sys, re, gzip, collections, statistics as st
f, a, b = sys.argv[1:4]
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b)
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
py = re.compile(r'^\[?(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d)[,.]?(\d*)')
starts = []; other = []
import collections as C
Q = C.deque()
for l in gzip.open(f, 'rt', errors='ignore'):
    if l[:1] == 'I':
        if 'Executables' not in l: continue
        m = rx.match(l)
        if not m or m.group(2) != '0x0x0_TC0': continue
        t = sec(m.group(1))
        if m.group(3) == 'Start': Q.append(t); continue
        if not Q: continue
        s0 = Q.popleft(); name = m.group(4) or ''
        if A - 5 <= s0 <= B + 5 and (name.startswith('unquant') or name.startswith('muse_spark')): starts.append(s0)
        continue
    if ' PP0 ' in l[:60]:
        m = py.match(l)
        if not m: continue
        t = sec(m.group(2)) + (float('0.' + m.group(3)) if m.group(3) else 0)
        if A - 5 <= t <= B + 5: other.append((t, l[:400]))
starts.sort(); other.sort()
ticks = [(starts[i], starts[i + 1] - starts[i]) for i in range(len(starts) - 1) if A <= starts[i] <= B]
tot = sum(d for _, d in ticks); med = st.median(d for _, d in ticks)
print('ticks %d, sum %.0f s, median %.0f ms' % (len(ticks), tot, med * 1e3))
for lo, hi in ((0, .12), (.12, .26), (.26, .4), (.4, 1), (1, 5), (5, 1e9)):
    s = [d for _, d in ticks if lo <= d < hi]
    print('  tick %.2f to %.2f s: %5d ticks, %6.0f s = %4.1f%% of the phase, excess over the median %.0f s' % (lo, min(hi, 99), len(s), sum(s), 100 * sum(s) / (B - A), sum(max(0, d - med) for d in s)))
import bisect
ot = [t for t, _ in other]
kinds = collections.Counter(); ex = collections.Counter(); shown = 0
key = re.compile(r'(Prefill batch|push|pull|evict|recall|admit|stage store|offload|gc|compile|Compil|load_back|load back|hicache|HiCache|WARNING|ERROR)', re.I)
for t0, d in ticks:
    if d < 0.4: continue
    i = bisect.bisect_left(ot, t0); j = bisect.bisect_right(ot, t0 + d)
    ks = set()
    for _, l in other[i:j]:
        for m in key.finditer(l): ks.add(m.group(1).lower())
    k = '+'.join(sorted(ks)) or '(no rank-0 host line)'
    kinds[k] += 1; ex[k] += d - med
    if shown < 6 and d > 1:
        shown += 1; print('--- tick at %02d:%02d:%05.2f of %.2f s' % (t0 // 3600, t0 % 3600 // 60, t0 % 60, d))
        for _, l in other[i:j][:6]: print('     ', l[:230].rstrip())
print('ticks over 0.4 s by what rank 0 logged inside them (count, excess seconds):')
for k, c in ex.most_common(12): print('  %-60s %5d %7.0f s' % (k[:60], kinds[k], c))
