"""dechour.py T0 T1 < decode diag (stdin): the decode engine's window from device 0x0x0_TC0's launch log and rank 0's lines."""
import re, sys, collections
t0, t1 = float(sys.argv[1]), float(sys.argv[2]); WIN = t1 - t0
S = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesStart')
D = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesComplete\(([^)]*)\)')
B = re.compile(r'\[\d+-\d+-\d+ (\d\d):(\d\d):(\d\d) TP0\] Decode batch, #running-req: (\d+),.*accept len: ([\d.]+), accept rate: ([\d.]+).*#prealloc-req: (\d+), #transfer-req: (\d+).*gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)')
starts = collections.deque(); prev = None; pe = None
fam = collections.Counter(); cnt = collections.Counter(); busy = 0.0; gaps = []; batches = []; stage = []; nver = 0; vdur = []
def family(n):
    if n.startswith('unquant') and n.endswith('_fwd'): return 'target verify forward'
    if n.startswith('dflash'): return 'draft programs'
    if n.startswith('spec_ops'): return 'accept / commit programs'
    return 'small programs (index, copy, pad, ...)'
for l in sys.stdin:
    if l[0] == 'I':
        m = S.match(l)
        if m:
            starts.append(int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])); continue
        m = D.match(l)
        if m and starts:
            t = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]); s = starts.popleft()
            a = s if prev is None else max(s, prev); prev = t
            if t < t0 or a > t1: continue
            a2, b2 = max(a, t0), min(t, t1); k = family(m[4])
            fam[k] += b2 - a2; cnt[k] += 1; busy += b2 - a2
            if k == 'target verify forward': nver += 1; vdur.append(b2 - a2)
            if pe is not None and a2 > pe: gaps.append(a2 - pe)
            pe = b2
        continue
    m = B.search(l)
    if m:
        t = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
        if t0 <= t <= t1: batches.append((t, int(m[4]), float(m[5]), float(m[6]), int(m[7]), int(m[8]), float(m[9]), int(m[10])))
        continue
    if 'TP0' in l and ('stages ms' in l or 'Cache wait diag' in l or 'KV free fence' in l):
        stage.append(l.strip()[:900])
print(f"DECODE DEVICE busy {100*busy/WIN:.1f}% ({busy:.0f} s), idle {100*(WIN-busy)/WIN:.1f}% ({WIN-busy:.0f} s)")
for k, v in fam.most_common(): print(f"  {k:40s} {v:7.0f} s = {100*v/WIN:5.1f}%  n={cnt[k]:8d}  {1e3*v/max(cnt[k],1):7.2f} ms each")
vdur.sort()
print(f"  steps (verify forwards) {nver} = {nver/WIN:.1f}/s, cycle {1e3*WIN/max(nver,1):.2f} ms; verify p50 {1e3*vdur[len(vdur)//2]:.2f} ms, p90 {1e3*vdur[int(.9*len(vdur))]:.2f} ms")
g = sorted(gaps); big = [x for x in g if x > 0.02]
print(f"  idle gaps: all {len(g)} total {sum(g):.0f} s; >1 ms: {sum(1 for x in g if x>1e-3)} total {sum(x for x in g if x>1e-3):.0f} s; >20 ms: {len(big)} total {sum(big):.0f} s" + (f", mean {1e3*sum(big)/len(big):.0f} ms, max {big[-1]:.1f} s" if big else ""))
for lo, hi in ((0, 1e-3), (1e-3, 5e-3), (5e-3, 0.02), (0.02, 0.1), (0.1, 1), (1, 1e9)):
    s = [x for x in g if lo <= x < hi]; print(f"    gaps {lo*1e3:7.0f}-{hi*1e3 if hi<1e8 else float('inf'):7.0f} ms: n={len(s):8d} total {sum(s):6.0f} s = {100*sum(s)/WIN:4.1f}%")
nb = len(batches)
if nb:
    r = sorted(b[1] for b in batches)
    print(f"DECODE BATCH LINES {nb}: running-req mean {sum(r)/nb:.2f}, p50 {r[nb//2]}, p90 {r[int(.9*nb)]}, max {r[-1]}; share at >=12: {100*sum(1 for x in r if x>=12)/nb:.1f}%, at >=16: {100*sum(1 for x in r if x>=16)/nb:.1f}%, at <=4: {100*sum(1 for x in r if x<=4)/nb:.1f}%, at 0: {100*sum(1 for x in r if x==0)/nb:.1f}%")
    print(f"  accept len mean {sum(b[2] for b in batches)/nb:.2f}, accept rate {sum(b[3] for b in batches)/nb:.2f}, gen tok/s mean {sum(b[6] for b in batches)/nb:.0f}")
    print(f"  prealloc-req mean {sum(b[4] for b in batches)/nb:.2f}, transfer-req mean {sum(b[5] for b in batches)/nb:.2f}, queue-req mean {sum(b[7] for b in batches)/nb:.2f} (max {max(b[7] for b in batches)})")
print("stage/diag lines on rank 0:", len(stage))
for s in stage[len(stage)//2:len(stage)//2+2]: print("  ", s)
