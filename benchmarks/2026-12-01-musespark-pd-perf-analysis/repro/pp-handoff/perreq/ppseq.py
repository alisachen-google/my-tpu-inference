"""ppseq.py <prefill log gz> <HH:MM:SS start> <HH:MM:SS end> [device, default 0x0x0_TC0]: on one device, split the
custom-kernel launches by what completes next (ignoring cat/add/index_copy and other sub-millisecond programs):
a forward program, or another custom kernel. Serial run time as in ppprog.py."""
import sys, re, gzip, collections
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]; dev = sys.argv[4] if len(sys.argv) > 4 else '0x0x0_TC0'
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b); T = B - A
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \(' + re.escape(dev) + r'\)Executables(Start|Complete)(?:\(([^)]*)\))?')
Q = collections.deque(); last = 0.0; ev = []
for l in gzip.open(f, 'rt', errors='ignore'):
    if l[:1] != 'I' or dev not in l or 'Executables' not in l: continue
    m = rx.match(l)
    if not m: continue
    t = sec(m.group(1))
    if m.group(2) == 'Start': Q.append(t)
    elif Q:
        s = max(Q.popleft(), last); last = t
        if A <= t <= B:
            n = m.group(3) or '?'
            k = 'F' if ('fwd' in n or n.startswith('unquant')) else ('K' if 'custom_kernel' in n else 'o')
            ev.append((k, t - s, n))
big = [(k, d) for k, d, n in ev if k in 'FK']
grp = collections.defaultdict(lambda: [0, 0.0]); hist = collections.defaultdict(collections.Counter)
for i, (k, d) in enumerate(big):
    if k != 'K': continue
    nxt = big[i + 1][0] if i + 1 < len(big) else '-'
    prv = big[i - 1][0] if i else '-'
    key = ('before a forward' if nxt == 'F' else 'not before a forward') + (', after a forward' if prv == 'F' else ', after a kernel')
    grp[key][0] += 1; grp[key][1] += d
    hist[key][min(200, int(d * 1000 // 20) * 20)] += 1
fw = sum(d for k, d in big if k == 'F'); nf = sum(1 for k, d in big if k == 'F')
print(f'{dev}: phase {T:.0f} s; forward programs {nf}, {100*fw/T:.1f}% of the time, mean {1000*fw/max(1,nf):.1f} ms')
for key, (c, d) in sorted(grp.items(), key=lambda x: -x[1][1]):
    h = ' '.join(f'{b}+:{n}' for b, n in sorted(hist[key].items()))
    print(f'  custom kernel {key:42s} {c:7d} launches, {100*d/T:5.1f}% of the time, mean {1000*d/c:6.1f} ms | ms histogram {h}')
