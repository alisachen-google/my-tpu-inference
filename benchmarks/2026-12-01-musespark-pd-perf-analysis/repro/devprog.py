"""devprog.py <log gz> <start> <end>: per program name on device 0x0x0_TC0: count, total launch-to-complete seconds, mean ms; plus union busy."""
import sys, re, gzip, collections
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b); T = B - A
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \(0x0x0_TC0\)Executables(Start|Complete)(?:\(([^)]*)\))?')
q = collections.deque(); IV = []
for l in gzip.open(f, 'rt', errors='ignore'):
    if l[:1] != 'I' or '(0x0x0_TC0)Executables' not in l: continue
    m = rx.match(l)
    if not m: continue
    t = sec(m.group(1))
    if m.group(2) == 'Start': q.append(t)
    elif q:
        s = q.popleft()
        if t >= A and s <= B: IV.append((max(s, A), min(t, B), re.sub(r'\d+', '#', m.group(3) or '').replace('tt_jit_', '')))
iv = sorted((s, e) for s, e, n in IV); tot = 0.0; cs = ce = None
for s, e in iv:
    if cs is None: cs, ce = s, e
    elif s <= ce: ce = max(ce, e)
    else: tot += ce - cs; cs, ce = s, e
if cs is not None: tot += ce - cs
print(f'{f.split("/")[-1]}: device 0x0x0_TC0, window {T:.0f} s, something in flight {100 * tot / T:.1f}%, programs {len(IV)}')
by = collections.defaultdict(lambda: [0, 0.0])
for s, e, n in IV: by[n][0] += 1; by[n][1] += e - s
for n, (c, v) in sorted(by.items(), key=lambda x: -x[1][1])[:14]: print(f'  {n[:60]:60s} n={c:7d} total {v:7.0f} s = {100 * v / T:5.1f}% of the phase, mean {1000 * v / c:7.2f} ms')
