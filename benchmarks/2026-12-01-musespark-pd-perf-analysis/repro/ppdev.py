"""ppdev.py <engine log gz> <HH:MM:SS start> <HH:MM:SS end>: per device, serial run time by program name (as
ppprog.py, names kept apart per device). Shows which devices run which programs and for how long."""
import sys, re, gzip, collections
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b); T = B - A
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
Q = collections.defaultdict(collections.deque); last = {}; tot = collections.defaultdict(lambda: collections.defaultdict(float)); cnt = collections.defaultdict(collections.Counter)
for l in gzip.open(f, 'rt', errors='ignore'):
    if l[:1] != 'I' or 'Executables' not in l: continue
    m = rx.match(l)
    if not m: continue
    t = sec(m.group(1)); d = m.group(2)
    if m.group(3) == 'Start': Q[d].append(t)
    elif Q[d]:
        s = max(Q[d].popleft(), last.get(d, 0.0)); last[d] = t
        if t >= A and s <= B:
            n = (m.group(4) or '?').replace('tt_jit_', '').replace('call_custom_kernel_custom_kernel', 'custom_kernel')
            tot[d][n] += max(0.0, min(t, B) - max(s, A)); cnt[d][n] += 1
for d in sorted(tot):
    top = sorted(tot[d].items(), key=lambda x: -x[1])[:4]
    print(d, f'busy {100*sum(tot[d].values())/T:5.1f}% |', ' | '.join(f'{n[:30]} x{cnt[d][n]} {100*v/T:.1f}% ({1000*v/cnt[d][n]:.0f} ms)' for n, v in top))
