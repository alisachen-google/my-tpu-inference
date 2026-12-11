"""pfidle.py T0 T1 < prefill diag: device time on 0x0x0_TC0, idle gaps, and what the scheduler's batch lines say around them."""
import re, sys, collections, bisect
t0, t1 = float(sys.argv[1]), float(sys.argv[2]); WIN = t1 - t0
S = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesStart')
D = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesComplete\(([^)]*)\)')
B = re.compile(r' (\d\d):(\d\d):(\d\d) TP0.*Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), #hbm-hit-token: (\d+), #host-hit-token: (\d+), full token usage: ([\d.]+), window_\d+ token usage: ([\d.]+), #running-req: (\d+), #queue-req: (\d+), #pending-token: (\d+), #bootstrap-req: (\d+), #inflight-req: (\d+)')
F = re.compile(r' (\d\d):(\d\d):(\d\d) TP0.*KV free fence over (\d+)s: pages held (\d+).*device syncs (\d+) \(([0-9.]+) per allocation, ([0-9.]+) ms\)')
starts = collections.deque(); prev = None; pe = None
fam = collections.Counter(); cnt = collections.Counter(); gaps = []; fwd = []; pb = []; fence = []; other = collections.Counter()
for l in sys.stdin:
    if l[0] == 'I':
        m = S.match(l)
        if m: starts.append(int(m[1])*3600+int(m[2])*60+float(m[3])); continue
        m = D.match(l)
        if m and starts:
            t = int(m[1])*3600+int(m[2])*60+float(m[3]); s = starts.popleft()
            a = s if prev is None else max(s, prev); prev = t
            if t < t0 or a > t1: continue
            a2, b2 = max(a, t0), min(t, t1); n = m[4]
            k = 'prefill forward' if n.startswith('unquant') and n.endswith('_fwd') else ('draft' if n.startswith('dflash') else 'small programs')
            fam[k] += b2-a2; cnt[k] += 1
            if k == 'prefill forward': fwd.append(b2-a2)
            if k == 'small programs': other[re.sub(r'\d+', 'N', n)[:40]] += 1
            if pe is not None and a2 > pe: gaps.append((pe, a2))
            pe = b2
        continue
    m = B.search(l)
    if m:
        t = int(m[1])*3600+int(m[2])*60+int(m[3])
        if t0 <= t <= t1: pb.append((t,)+tuple(float(x) if '.' in x else int(x) for x in m.groups()[3:]))
        continue
    m = F.search(l)
    if m:
        t = int(m[1])*3600+int(m[2])*60+int(m[3])
        if t0 <= t <= t1: fence.append((int(m[6]), float(m[8]), int(m[5])))
busy = sum(fam.values())
print(f"PREFILL DEVICE (0x0x0_TC0), {WIN:.0f} s: busy {100*busy/WIN:.1f}%, idle {100*(WIN-busy)/WIN:.1f}% ({WIN-busy:.0f} s)")
for k, v in fam.most_common(): print(f"  {k:18s} {v:7.0f} s = {100*v/WIN:5.1f}%  n={cnt[k]:7d}  {1e3*v/max(cnt[k],1):8.2f} ms each")
fwd.sort()
if fwd: print(f"  forward p10/p50/p90 {1e3*fwd[len(fwd)//10]:.0f}/{1e3*fwd[len(fwd)//2]:.0f}/{1e3*fwd[int(.9*len(fwd))]:.0f} ms")
print("  small programs by name:", other.most_common(6))
gl = [b-a for a, b in gaps]
print(f"IDLE GAPS: {len(gl)} gaps, {sum(gl):.0f} s")
for lo, hi in ((0, .005), (.005, .02), (.02, .1), (.1, .5), (.5, 2), (2, 10), (10, 1e9)):
    s = [x for x in gl if lo <= x < hi]; print(f"    {lo*1e3:7.0f} - {hi*1e3 if hi<1e8 else float('inf'):7.0f} ms: n={len(s):6d} total {sum(s):6.0f} s = {100*sum(s)/WIN:5.1f}% of window")
# batch lines
n = len(pb)
if n:
    new = sum(p[2] for p in pb); cached = sum(p[3] for p in pb); hbm = sum(p[4] for p in pb); host = sum(p[5] for p in pb)
    print(f"BATCH LINES: {n} batches, {sum(p[1] for p in pb)} new-seq; new tokens {new/1e6:.1f}M ({new/n:.0f} per batch, {new/WIN:.0f} per s), cached {cached/1e6:.1f}M, hit rate {cached/max(new+cached,1):.3f} (device {hbm/1e6:.1f}M, host {host/1e6:.1f}M = {100*host/max(cached,1):.0f}% of hits)")
    print(f"  device pool usage mean {sum(p[6] for p in pb)/n:.2f}, window pool usage mean {sum(p[7] for p in pb)/n:.2f}; queue mean {sum(p[9] for p in pb)/n:.1f}, queue=0 on {100*sum(1 for p in pb if p[9]==0)/n:.0f}% of batches; pending tokens mean {sum(p[10] for p in pb)/n/1e6:.2f}M; bootstrap mean {sum(p[11] for p in pb)/n:.1f}; inflight mean {sum(p[12] for p in pb)/n:.1f}")
    full = sum(1 for p in pb if p[2] >= 8192); print(f"  batches at the 8,192-token cap: {100*full/n:.0f}%; batches with host hits: {100*sum(1 for p in pb if p[5]>0)/n:.0f}%; batches with zero cached tokens: {100*sum(1 for p in pb if p[3]==0)/n:.0f}%")
    # big gaps: what does the next batch line say
    ts = [p[0] for p in pb]; cl = collections.Counter(); cs = collections.Counter()
    for a, b in gaps:
        g = b-a
        if g < 0.1: continue
        i = bisect.bisect_left(ts, int(b)-1)
        if i >= n: continue
        p = pb[i]
        k = ('queue>0' if p[9] > 0 else 'queue=0') + (', next batch loads from host' if p[5] > 0 else '')
        cl[k] += 1; cs[k] += g
    print("  gaps >= 100 ms by the state of the next batch line:")
    for k, v in cs.most_common(): print(f"    {k:40s} n={cl[k]:5d} {v:6.0f} s = {100*v/WIN:5.1f}%")
if fence: print(f"KV FREE FENCE: device syncs {sum(f[0] for f in fence)}, {sum(f[0]*f[1] for f in fence)/1e3:.0f} s; pages held {sum(f[2] for f in fence)}")
