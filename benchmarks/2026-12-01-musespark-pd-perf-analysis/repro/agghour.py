"""agghour.py [WIN=3600] < aggregated diag (stdin): the engine's timed hour from device 0x0x0_TC0's launch log and rank 0's batch lines."""
import re, sys, collections
WIN = float(sys.argv[1]) if len(sys.argv) > 1 else 3600.0
S = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesStart')
D = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesComplete\(([^)]*)\)')
P = re.compile(r'\[\d+-\d+-\d+ (\d\d):(\d\d):(\d\d) TP0\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), #hbm-hit-token: (\d+), #host-hit-token: (\d+).*#running-req: (\d+), #queue-req: (\d+)')
B = re.compile(r'\[\d+-\d+-\d+ (\d\d):(\d\d):(\d\d) TP0\] Decode batch, #running-req: (\d+),.*accept len: ([\d.]+).*gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)')
starts = collections.deque(); prev = None; runs = []; pb = []; db = []
for l in sys.stdin:
    if l[0] == 'I':
        m = S.match(l)
        if m: starts.append(int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])); continue
        m = D.match(l)
        if m and starts:
            t = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]); s = starts.popleft()
            a = s if prev is None else max(s, prev); prev = t; runs.append((a, t, re.sub(r'\d+', '#', m[4])))
        continue
    m = P.search(l)
    if m: pb.append((int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]),) + tuple(int(x) for x in m.groups()[3:])); continue
    m = B.search(l)
    if m: db.append((int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]), int(m[4]), float(m[5]), float(m[6]), int(m[7])))
t1 = max(p[0] for p in pb) - 15; t0 = t1 - WIN
print(f"window {t0:.0f}..{t1:.0f} s of day")
fam = collections.Counter(); cnt = collections.Counter(); busy = 0.0; gaps = []; pe = None; big = []; small = []
names = collections.Counter()
for a, b, name in runs:
    if b < t0 or a > t1: continue
    a2, b2 = max(a, t0), min(b, t1); d = b2 - a2
    if 'compile_mlir_as_strided' in name:
        k = 'prefill forward (>= 40 ms)' if d >= 0.04 else 'decode step forward (< 40 ms)'
        (big if d >= 0.04 else small).append(d)
    elif 'draft' in name: k = 'draft programs'
    else: k = 'small programs'
    fam[k] += d; cnt[k] += 1; busy += d; names[name] += d
    if pe is not None and a2 > pe: gaps.append(a2 - pe)
    pe = b2
print(f"DEVICE busy {100*busy/WIN:.1f}% ({busy:.0f} s), idle {100*(WIN-busy)/WIN:.1f}% ({WIN-busy:.0f} s)")
for k, v in fam.most_common(): print(f"  {k:32s} {v:7.0f} s = {100*v/WIN:5.1f}%  n={cnt[k]:8d}  {1e3*v/max(cnt[k],1):8.2f} ms each")
for nm, v in names.most_common(6): print(f"    by name: {v:7.0f} s  {nm[:90]}")
big.sort(); small.sort()
if big: print(f"  prefill forwards: p10 {1e3*big[len(big)//10]:.0f} ms, p50 {1e3*big[len(big)//2]:.0f}, p90 {1e3*big[int(.9*len(big))]:.0f}, max {big[-1]:.2f} s")
if small: print(f"  decode forwards: p50 {1e3*small[len(small)//2]:.2f} ms, p90 {1e3*small[int(.9*len(small))]:.2f} ms; {len(small)/WIN:.1f} per s")
# histogram of forward durations to check the 40 ms split
allf = sorted(big + small)
for lo, hi in ((0, .005), (.005, .01), (.01, .02), (.02, .04), (.04, .1), (.1, .3), (.3, 1), (1, 99)):
    s = [x for x in allf if lo <= x < hi]; print(f"    forward {lo*1e3:5.0f}-{hi*1e3:5.0f} ms: n={len(s):7d} total {sum(s):6.0f} s")
g = sorted(gaps); bg = [x for x in g if x > 0.02]
print(f"  idle gaps: >1 ms {sum(1 for x in g if x>1e-3)} total {sum(x for x in g if x>1e-3):.0f} s; >20 ms: {len(bg)} total {sum(bg):.0f} s; >100 ms: {sum(1 for x in g if x>.1)} total {sum(x for x in g if x>.1):.0f} s")
w = [p for p in pb if t0 <= p[0] <= t1]; nb = len(w)
new = sum(p[2] for p in w); cached = sum(p[3] for p in w); hbm = sum(p[4] for p in w); host = sum(p[5] for p in w)
print(f"PREFILL BATCH LINES {nb} ({nb/WIN:.2f}/s): new seqs {sum(p[1] for p in w)} ({sum(p[1] for p in w)/nb:.2f}/batch), new tokens {new/WIN:.0f}/s, {new/nb:.0f}/batch, hit {100*cached/(cached+new):.2f}%, from host {100*host/max(host+hbm,1):.1f}% of hits")
q = sorted(p[7] for p in w); print(f"  queue at batch formation mean {sum(q)/nb:.2f}, p50 {q[nb//2]}, p90 {q[int(.9*nb)]}, max {q[-1]}; queue 0: {100*sum(1 for x in q if x==0)/nb:.1f}%; running-req mean {sum(p[6] for p in w)/nb:.2f}")
d = [x for x in db if t0 <= x[0] <= t1]; nd = len(d)
r = sorted(x[1] for x in d)
print(f"DECODE BATCH LINES {nd}: running-req mean {sum(r)/nd:.2f}, p50 {r[nd//2]}, p90 {r[int(.9*nd)]}, max {r[-1]}; accept len {sum(x[2] for x in d)/nd:.2f}; gen tok/s mean {sum(x[3] for x in d)/nd:.0f}; queue-req mean {sum(x[4] for x in d)/nd:.2f}")
