"""ppprog.py <engine log gz> <HH:MM:SS start> <HH:MM:SS end>: device time by program over the phase, from the
device launch events (Start/Complete pairs, first in first out per device; a device runs one program at a time, so a program's time starts at the later of its launch and the previous completion). Prints,
per program name (digits folded), launches, mean ms, and the share of device time (sum over devices / devices)."""
import sys, re, gzip, collections
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b); T = B - A
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
Q = collections.defaultdict(collections.deque); tot = collections.defaultdict(float); cnt = collections.Counter(); devs = set(); last = {}
for l in gzip.open(f, 'rt', errors='ignore'):
    if l[:1] != 'I' or 'Executables' not in l: continue
    m = rx.match(l)
    if not m: continue
    t = sec(m.group(1)); d = m.group(2); devs.add(d)
    if m.group(3) == 'Start': Q[d].append(t)
    elif Q[d]:
        s = Q[d].popleft()
        # A device runs one program at a time: this one ran from the later of its launch and the previous completion.
        s = max(s, last.get(d, 0.0)); last[d] = t
        if t >= A and s <= B:
            n = re.sub(r'\d+', '#', m.group(4) or '?').replace('tt_jit_', '')
            n = 'forward (fwd/unquant)' if ('fwd' in n or n.startswith('unquant')) else n
            tot[n] += max(0.0, min(t, B) - max(s, A)); cnt[n] += 1
D = max(1, len(devs)); allt = sum(tot.values())
print(f'{f.split("/")[-1]}: {len(devs)} devices, phase {T:.0f} s; a program running {100*allt/(T*D):.1f}% of device time')
for n, v in sorted(tot.items(), key=lambda x: -x[1])[:12]:
    print(f'  {n[:44]:44s} launches {cnt[n]:8d}  mean {1000*v/cnt[n]:7.2f} ms  share of device time {100*v/(T*D):5.1f}%')
