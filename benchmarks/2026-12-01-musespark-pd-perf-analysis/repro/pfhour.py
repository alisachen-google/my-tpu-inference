"""pfhour.py <ab.JOB prefix> [WIN=3600]: the prefill engine's timed hour, from rank 0's lines.
Device: FIFO pairing of the launch log. Scheduler: the 60 s 'Cache wait diag' windows. Batches: 'Prefill batch' lines."""
import re, sys, collections
T = sys.argv[1]; WIN = int(sys.argv[2]) if len(sys.argv) > 2 else 3600
def sec(t):
    h, m, s = t.split(':'); return int(h) * 3600 + int(m) * 60 + float(s)
pb = []; tm = []; fence = []
for l in open(T + '.pb', errors='replace'):
    m = re.search(r' (\d\d:\d\d:\d\d) TP0.*#new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), #hbm-hit-token: (\d+), #host-hit-token: (\d+).*#running-req: (\d+), #queue-req: (\d+), #pending-token: (\d+).*#inflight-req: (\d+)', l)
    if m: pb.append((sec(m.group(1)),) + tuple(int(x) for x in m.groups()[1:])); continue
    m = re.search(r' (\d\d:\d\d:\d\d) TP0.*Cache wait diag over (\d+)s: (.*)$', l.strip())
    if m:
        body = m.group(3); cs, _, rest = body.partition('; tokens: '); tk, _, stg = rest.partition('; stages ms: ')
        d = {'t': sec(m.group(1)), 'span': int(m.group(2)), 'c': {}, 'st': {}}
        for name, c, ms in re.findall(r'(\w+) (\d+) / (\d+) ms', cs): d['c'][name] = (int(c), int(ms))
        for name, n in re.findall(r'(\w+) (\d+)', stg): d['st'][name] = int(n)
        tm.append(d); continue
    m = re.search(r' (\d\d:\d\d:\d\d) TP0.*KV free fence over (\d+)s: .*device syncs (\d+) \(([0-9.]+) per allocation, ([0-9.]+) ms\)', l)
    if m: fence.append((sec(m.group(1)), int(m.group(3)), float(m.group(5))))
last = max(p[0] for p in pb if p[2] > 1); t1 = last - 15; t0 = t1 - WIN
print(f"window {t0:.0f}..{t1:.0f} s of day, {WIN} s")
# ---- device
ev = []
for l in open(T + '.exe', errors='replace'):
    p = l.split()
    if len(p) >= 2 and p[1] in ('Start', 'Complete'): ev.append((sec(p[0]), p[1], p[2] if len(p) > 2 else ''))
starts = collections.deque(); prev = None; runs = []
for t, k, name in ev:
    if k == 'Start': starts.append(t)
    elif starts:
        s = starts.popleft(); a = s if prev is None else max(s, prev); runs.append((a, t, name)); prev = t
fam = collections.Counter(); busy = 0.0; gaps = []; pe = None; nf = 0
for a, b, name in runs:
    if b < t0 or a > t1: continue
    a2, b2 = max(a, t0), min(b, t1)
    busy += b2 - a2
    key = 'forward' if 'unquant' in name and 'fwd' in name else ('draft forward' if 'dflash' in name else 'other programs')
    fam[key] += b2 - a2; nf += key == 'forward'
    if pe is not None and a2 - pe > 0: gaps.append((pe, a2))
    pe = b2
idle = WIN - busy
print(f"DEVICE busy {100*busy/WIN:.1f}% | " + ", ".join(f"{k} {100*v/WIN:.1f}% ({v:.0f} s)" for k, v in fam.most_common()) + f" | idle {100*idle/WIN:.1f}% ({idle:.0f} s); forwards {nf}, {1e3*fam['forward']/max(nf,1):.0f} ms each")
big = [g for g in gaps if g[1] - g[0] > 0.02]
gl = sorted(g[1] - g[0] for g in big)
print(f"  idle gaps >20 ms: {len(big)}, {sum(gl):.0f} s, mean {1e3*sum(gl)/len(gl):.0f} ms, p50 {1e3*gl[len(gl)//2]:.0f}, p90 {1e3*gl[int(.9*len(gl))]:.0f}, max {gl[-1]:.1f} s")
for lo, hi in ((0.02, 0.1), (0.1, 0.5), (0.5, 1), (1, 2), (2, 5), (5, 1e9)):
    s = [x for x in gl if lo <= x < hi]; print(f"    {lo:>4}-{hi if hi<1e8 else 'inf':>4} s: n={len(s):5d} total {sum(s):6.0f} s = {100*sum(s)/WIN:4.1f}% of the hour")
# ---- scheduler
rs = [r for r in tm if t0 + 30 <= r['t'] <= t1 + 30]; span = sum(r['span'] for r in rs)
st = collections.Counter(); c = collections.Counter(); n = collections.Counter()
for r in rs:
    for k, v in r['st'].items(): st[k] += v
    for k, (cn, ms) in r['c'].items(): c[k] += ms; n[k] += cn
tot = sum(st.values())
print(f"SCHEDULER rank 0: {len(rs)} windows, {span} s; stage total {tot/1e3:.0f} s")
for k, v in st.most_common(): print(f"  stage {k:28s} {v/1e3:7.0f} s = {100*v/1e3/span:5.1f}% of wall")
print("  inside the stages (counters; some nest in others):")
for k, v in c.most_common(): print(f"    {k:24s} calls {n[k]:6d}  {v/1e3:7.1f} s = {100*v/1e3/span:5.1f}% of wall  {v/max(n[k],1):8.1f} ms each")
fs = [f for f in fence if t0 <= f[0] <= t1 + 30]
print(f"  KV free fence: device syncs {sum(f[1] for f in fs)}, {sum(f[2] for f in fs)/1e3:.0f} s")
# ---- batches
w = [p for p in pb if t0 <= p[0] <= t1]
nb = len(w); new = sum(p[2] for p in w); cached = sum(p[3] for p in w); hbm = sum(p[4] for p in w); host = sum(p[5] for p in w)
print(f"BATCHES {nb} ({nb/WIN:.2f}/s), new seqs {sum(p[1] for p in w)} ({sum(p[1] for p in w)/nb:.2f} per batch), new tokens {new} ({new/WIN:.0f}/s, {new/nb:.0f} per batch), cached {cached}, hit {100*cached/(cached+new):.2f}%, from host {100*host/max(host+hbm,1):.1f}% of hits")
q = sorted(p[7] for p in w); r = [p[6] for p in w]
print(f"  queue at batch formation: mean {sum(q)/nb:.2f}, p50 {q[nb//2]}, p90 {q[int(.9*nb)]}, max {q[-1]}; share of batches with queue 0: {100*sum(1 for x in q if x==0)/nb:.1f}%, >=1: {100*sum(1 for x in q if x>=1)/nb:.1f}%, >=4: {100*sum(1 for x in q if x>=4)/nb:.1f}%")
print(f"  running-req mean {sum(r)/nb:.2f}; pending tokens mean {sum(p[8] for p in w)/nb:.0f}; inflight mean {sum(p[9] for p in w)/nb:.2f}")
# time-weighted queue state: each batch line's queue holds until the next line
tq = collections.Counter()
for a, b in zip(w, w[1:]):
    tq['queue>=1' if a[7] >= 1 else ('pending tokens only' if a[8] > 0 else 'nothing waiting')] += b[0] - a[0]
tt = sum(tq.values()) or 1
print("  time-weighted (1 s resolution): " + ", ".join(f"{k} {100*v/tt:.1f}%" for k, v in tq.most_common()))
