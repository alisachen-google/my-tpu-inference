"""ppprogx.py <engine log gz> <HH:MM:SS start> <HH:MM:SS end> [<substring>]: like ppprog.py but keeps each program's
full name (top 22 by device time), and prints a histogram of launch durations for programs whose name holds
<substring> (default index_copy), with the device time in each bin."""
import sys, re, gzip, collections
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]; sub = sys.argv[4] if len(sys.argv) > 4 else 'index_copy'
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b); T = B - A
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
Q = collections.defaultdict(collections.deque); tot = collections.defaultdict(float); cnt = collections.Counter(); devs = set(); last = {}
edges = [0.5, 1, 2, 4, 8, 16, 32, 64, 128, 1e9]; hn = [0] * len(edges); ht = [0.0] * len(edges)
for l in gzip.open(f, 'rt', errors='ignore'):
    if l[:1] != 'I' or 'Executables' not in l: continue
    m = rx.match(l)
    if not m: continue
    t = sec(m.group(1)); d = m.group(2); devs.add(d)
    if m.group(3) == 'Start': Q[d].append(t)
    elif Q[d]:
        s = Q[d].popleft(); s = max(s, last.get(d, 0.0)); last[d] = t
        if t >= A and s <= B:
            n = (m.group(4) or '?').replace('tt_jit_', '')
            dur = max(0.0, min(t, B) - max(s, A)); tot[n] += dur; cnt[n] += 1
            if sub in n:
                i = next(k for k, e in enumerate(edges) if dur * 1000 < e); hn[i] += 1; ht[i] += dur
D = max(1, len(devs)); allt = sum(tot.values())
print(f'{f.split("/")[-1]}: {len(devs)} devices, phase {T:.0f} s; a program running {100*allt/(T*D):.1f}% of device time; distinct programs {len(tot)}')
for n, v in sorted(tot.items(), key=lambda x: -x[1])[:int(__import__("os").environ.get("TOP", "22"))]:
    print(f'  {n[:70]:70s} launches {cnt[n]:8d}  mean {1000*v/cnt[n]:7.2f} ms  share {100*v/(T*D):5.1f}%')
print(f'launch durations of programs holding "{sub}":')
lo = 0
for e, n, t in zip(edges, hn, ht):
    print(f'  {lo:>5} to {e if e < 1e9 else "more":>5} ms: launches {n:7d} ({n/(T*D):6.2f} a device-second), device time {100*t/(T*D):5.2f}%'); lo = e
