#!/usr/bin/env python3
"""longtick2.py <prefill log gz> <t0> <t1>: for ticks over 0.4 s on the first stage, the scheduler state of the batch lines around
them (running, queue, pending) and all device programs that ran on stage 0 inside the tick."""
import sys, re, gzip, collections, statistics as st, bisect
f, a, b = sys.argv[1:4]
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b)
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
py = re.compile(r'^\[(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d)')
Q = collections.deque(); starts = []; prog = []; batch = []
for l in gzip.open(f, 'rt', errors='ignore'):
    if l[:1] == 'I':
        if 'Executables' not in l: continue
        m = rx.match(l)
        if not m or m.group(2) != '0x0x0_TC0': continue
        t = sec(m.group(1))
        if m.group(3) == 'Start': Q.append(t); continue
        if not Q: continue
        s0 = Q.popleft(); n = m.group(4) or ''
        if not (A - 5 <= s0 <= B + 5): continue
        if n.startswith('unquant') or n.startswith('muse_spark'): starts.append(s0)
        prog.append((s0, t, n[:40]))
        continue
    if ' PP0 ' not in l[:60] or 'Prefill batch' not in l: continue
    m = py.match(l)
    if not m: continue
    t = sec(m.group(2))
    if A - 5 <= t <= B + 5:
        g = lambda k: (re.search(k + r': (\d+)', l) or [0, '-1'])[1]
        batch.append((t, int(g('#new-seq')), int(g('#new-token')), int(g('#host-hit-token')), int(g('#running-req')), int(g('#queue-req')), l[l.find('#queue-req'):][:170].strip()))
starts.sort(); prog.sort()
ticks = [(starts[i], starts[i + 1] - starts[i]) for i in range(len(starts) - 1) if A <= starts[i] <= B]
med = st.median(d for _, d in ticks)
bt = [x[0] for x in batch]; ps = [x[0] for x in prog]
def around(t0, d):
    i = bisect.bisect_left(bt, int(t0)); j = bisect.bisect_right(bt, t0 + d + 1)
    return batch[i:j]
print('example tail of a batch line:', batch[len(batch) // 2][6])
cls = collections.Counter(); exc = collections.Counter(); pin = collections.Counter(); pinn = collections.Counter()
for t0, d in ticks:
    if d < 0.4: continue
    bs = around(t0, d)
    q = max([x[5] for x in bs] or [-1]); r = max([x[4] for x in bs] or [-1]); hh = max([x[3] for x in bs] or [0])
    k = ('queue 0' if q == 0 else 'queue>0' if q > 0 else 'no batch line') + (', host load >50K' if hh > 50000 else '')
    cls[k] += 1; exc[k] += d - med
    i = bisect.bisect_left(ps, t0); j = bisect.bisect_left(ps, t0 + d)
    for s0, e, n in prog[i:j]:
        pin[n] += min(e, t0 + d) - s0; pinn[n] += 1
print('ticks over 0.4 s: by the scheduler lines around them (count, excess over the median)')
for k, c in exc.most_common(): print('  %-34s %5d %6.0f s' % (k, cls[k], c))
print('device programs on stage 0 launched inside those ticks (launch to completion seconds, count):')
for n, c in pin.most_common(12): print('  %-42s %7.0f s %6d' % (n, c, pinn[n]))
# gap structure: inside long ticks, the longest stretch with no program in flight on stage 0
idle = []
for t0, d in ticks:
    if d < 1.0: continue
    i = bisect.bisect_left(ps, t0); j = bisect.bisect_left(ps, t0 + d)
    cur = t0; free = 0.0; end = t0
    for s0, e, n in prog[i:j]:
        if s0 > end: free += s0 - end
        end = max(end, e)
    free += max(0, t0 + d - end)
    idle.append((d, free))
if idle: print('ticks over 1 s: %d, sum %.0f s, of which no program in flight on stage 0: %.0f s' % (len(idle), sum(x for x, _ in idle), sum(y for _, y in idle)))
