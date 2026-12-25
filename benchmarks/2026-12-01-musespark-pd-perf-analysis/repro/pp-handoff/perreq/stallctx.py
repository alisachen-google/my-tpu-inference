"""stallctx.py <decode log gz> <HH:MM:SS start> <HH:MM:SS end> [examples=2] [min ms=128]: on one device, find launches of a
program (default name holds index_copy) that run min ms or longer, print how the programs before and after them line up for a
few examples, and count over all of them: how many came in runs (back to back), the gap to the forward before and after."""
import sys, re, gzip, collections
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]; nex = int(sys.argv[4]) if len(sys.argv) > 4 else 2; minms = float(sys.argv[5]) if len(sys.argv) > 5 else 128
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:]); A, B = sec(a), sec(b)
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
dev = None; ev = []
for l in gzip.open(f, 'rt', errors='ignore'):
    if l[:1] != 'I' or 'Executables' not in l: continue
    m = rx.match(l)
    if not m: continue
    t = sec(m.group(1))
    if t < A or t > B: continue
    if dev is None: dev = m.group(2)
    if m.group(2) != dev: continue
    ev.append((t, m.group(3), m.group(4) or ''))
# device runs one program at a time: a program's run = from max(its Start, previous Complete) to its Complete
runs = []; prevc = None; q = collections.deque()
for t, k, n in ev:
    if k == 'Start': q.append(t)
    else:
        if not q: continue
        s = q.popleft(); beg = max(s, prevc) if prevc else s; runs.append((beg, t, n, s)); prevc = t
short = lambda n: n.replace('tt_jit_', '').replace('unquant_L918_', 'u.').replace('spec_ops_L267_', 'so.').replace('dflash_L1386_', 'df.').replace('execute_force_strides_as_strided_inverse', 'strided_inv')[:22]
longs = [i for i, r in enumerate(runs) if 'index_copy' in r[2] and (r[1] - r[0]) * 1000 >= minms]
print('%s %s: %d program runs; index_copy runs of %g ms or more: %d, total %.1f s' % (f.split('/')[-1], dev, len(runs), minms, len(longs), sum(runs[i][1] - runs[i][0] for i in longs)))
# group into bursts: long index_copy runs with no forward (split27 or other u.splitNN_fwd main) in between
isfwd = lambda n: n.startswith('unquant_L918_split') and n.endswith('_fwd') and n not in ('unquant_L918_split40_fwd',) and int(re.sub(r'\D', '', n.split('split')[1]) or 0) <= 27
bursts = []; cur = []
for i in longs:
    if cur and not any(isfwd(runs[j][2]) for j in range(cur[-1] + 1, i)): cur.append(i)
    else:
        if cur: bursts.append(cur)
        cur = [i]
if cur: bursts.append(cur)
def fwd_gap(bu):
    i0, i1 = bu[0], bu[-1]; p = i0 - 1
    while p >= 0 and not isfwd(runs[p][2]): p -= 1
    n = i1 + 1
    while n < len(runs) and not isfwd(runs[n][2]): n += 1
    if p < 0 or n >= len(runs): return None
    return runs[n][0] - runs[p][1], sum(runs[j][1] - runs[j][0] for j in range(p + 1, n) if 'index_copy' in runs[j][2]), sum(1 for j in range(p + 1, n) if 'index_copy' in runs[j][2]), p, n
G = [g for g in (fwd_gap(bu) for bu in bursts) if g]
if G:
    gaps = sorted(g[0] for g in G); ic = sum(g[1] for g in G)
    print('bursts between two forwards: %d; forward-to-forward gap median %.0f ms p90 %.0f max %.0f; sum of gaps %.1f s, of which index_copy %.1f s; index_copy calls a burst median %d max %d' % (
        len(G), gaps[len(gaps) // 2] * 1000, gaps[int(len(gaps) * .9)] * 1000, gaps[-1] * 1000, sum(gaps), ic, sorted(g[2] for g in G)[len(G) // 2], max(g[2] for g in G)))
    sizes = collections.Counter(); 
    for g in G:
        for j in range(g[3] + 1, g[4]):
            if 'index_copy' in runs[j][2]:
                d = (runs[j][1] - runs[j][0]) * 1000; sizes['<1' if d < 1 else '1-16' if d < 16 else '16-128' if d < 128 else '128-400' if d < 400 else '400+'] += 1
    print('index_copy runs inside those gaps by ms:', dict(sizes))
for g in G[len(G) // 2: len(G) // 2 + nex]:
    p, n = g[3], g[4]; t0 = runs[p][0]; print('--- example at %02d:%02d:%06.3f (ms from the forward before; program, ms it ran, ms it waited after its launch call)' % (t0 // 3600, t0 % 3600 // 60, t0 % 60))
    out = []
    for j in range(max(p - 3, 0), min(n + 4, len(runs))):
        be, en, nm, st = runs[j]; out.append('%+7.1f %s %.1f%s' % ((be - t0) * 1000, short(nm), (en - be) * 1000, (' (queued %.0f)' % ((be - st) * 1000)) if be - st > 0.002 else ''))
    print(' | '.join(out)[:1500])
