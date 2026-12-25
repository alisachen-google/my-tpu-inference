"""cachedturn_devtl.py <filtered engine log gz> <HH:MM:SS.s start> <HH:MM:SS.s end> [min_ms]
Device launch timeline in a window: one line per launch (start, duration, device, program), launches shorter
than min_ms (default 0) dropped.  Start/Complete are paired per device in order (as ppprogx.py does)."""
import sys, re, gzip, collections
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]; mn = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b)
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
Q = collections.defaultdict(collections.deque); last = {}; out = []
op = gzip.open if f.endswith('.gz') else open
for l in op(f, 'rt', errors='ignore'):
    if l[:1] != 'I' or 'Executables' not in l: continue
    ts = l[6:21]
    if ts < a[:8] and sec(ts) < A - 5: continue
    m = rx.match(l)
    if not m: continue
    t = sec(m.group(1)); d = m.group(2)
    if t > B + 5: break
    if m.group(3) == 'Start': Q[d].append(t)
    elif Q[d]:
        s = Q[d].popleft(); s2 = max(s, last.get(d, 0.0)); last[d] = t
        if t >= A and s <= B and (t - s2) * 1000 >= mn:
            out.append((s2, t, d, (m.group(4) or '?').replace('tt_jit_', ''), s))
hms = lambda t: '%02d:%02d:%06.3f' % (t // 3600, t % 3600 // 60, t % 60)
for s2, t, d, n, s in sorted(out):
    print(f'{hms(s2)} +{1000*(t-s2):8.2f} ms  {d}  {n}' + (f'   (queued {1000*(s2-s):.1f} ms)' if s2 - s > 0.002 else ''))
