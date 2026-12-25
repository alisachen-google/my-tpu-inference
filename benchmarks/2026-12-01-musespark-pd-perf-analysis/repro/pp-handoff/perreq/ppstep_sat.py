"""ppstep_sat.py <prefix> <start> <end>: the wave steps grouped by how many stages hold a chunk (8 = pipeline full).
Per group, share of wall time and the split of its device time: compute (sum of forwards), stages waiting while the
critical (last to arrive) device computes, transfer (all devices in the permute), critical device with nothing in
flight (host), small programs. Critical-path accounting: period = critical device's forward + small programs + host
gap + transfer."""
import sys, bisect, collections
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from ppstep_lib import *
pre, a, b = sys.argv[1:4]; A, B = sec(a), sec(b)
R = load_runs(pre + '.runs.tsv'); devs = sorted(R)
ORDER = ['0x0x0_TC0', '0x0x0_TC1', '0x1x0_TC0', '0x1x0_TC1', '1x1x0_TC0', '1x1x0_TC1', '1x0x0_TC0', '1x0x0_TC1']
P = {}
for d in devs:
    L = []; rr = R[d]
    for i, (s0, s, t, n) in enumerate(rr):
        if is_ck(n) and not (i + 1 < len(rr) and rr[i + 1][3] == 'uniform_'): L.append((t, s0, s, i))
    P[d] = L
ref = ORDER[1]
k0 = bisect.bisect_left(P[ref], (A,)); k1 = bisect.bisect_right(P[ref], (B,))
off = {d: len(P[d]) - len(P[ref]) for d in devs}
G = collections.defaultdict(lambda: collections.Counter()); per = collections.defaultdict(list)
critst = collections.defaultdict(collections.Counter); gapst = collections.defaultdict(collections.Counter)
for k in range(k0, k1):
    arr = {d: P[d][k + off[d]][2] for d in devs}
    dstar = max(arr, key=arr.get); Tall = arr[dstar]
    c = min(P[d][k + off[d]][0] for d in devs)
    fsum = 0.0; nf = 0; crit_f = crit_s = 0.0; fmax = 0.0
    for d in devs:
        i0 = P[d][k + off[d] - 1][3]; i1 = P[d][k + off[d]][3]
        fw = sum(t - s for s0, s, t, n in R[d][i0 + 1:i1] if is_fwd(n))
        if fw > 0: nf += 1
        fsum += fw; fmax = max(fmax, fw)
        if d == dstar:
            crit_f = fw; crit_s = sum(t - s for s0, s, t, n in R[d][i0 + 1:i1] if not is_fwd(n))
    cprev = P[dstar][k + off[dstar] - 1][0]
    p = P[ref][k][0] - P[ref][k - 1][0]
    own = max(0.0, c - Tall)
    gap = max(0.0, Tall - cprev - crit_f - crit_s)
    g = 'full (8 stages)' if nf == 8 else ('partly full (1-7)' if nf else 'empty (0)')
    x = G[g]; x['n'] += 1; x['wall'] += p; x['compute'] += fsum; x['critfwd'] += 8 * crit_f; x['transfer'] += 8 * own; x['host'] += 8 * gap; x['small'] += 8 * crit_s; x['fmax'] += fmax
    per[g].append(p); critst[g][ORDER.index(dstar)] += 1; gapst[g][ORDER.index(dstar)] += 8 * gap
tw = sum(x['wall'] for x in G.values())
print('group              steps  wall%  period ms  | of its device time: compute  waiting on the critical forward  transfer  critical host gap  small | compute if no waiting: mean sum of forwards / 8 = ms, mean slowest forward ms')
for g in ('full (8 stages)', 'partly full (1-7)', 'empty (0)'):
    x = G[g]; dt = 8 * x['wall']
    print('%-18s %5d  %4.1f%%  %7.1f    | %5.1f%%  %5.1f%%  %5.1f%%  %5.1f%%  %4.1f%% | %.1f, %.1f' % (g, x['n'], 100 * x['wall'] / tw, 1000 * x['wall'] / x['n'], 100 * x['compute'] / dt, 100 * (x['critfwd'] - x['compute']) / dt, 100 * x['transfer'] / dt, 100 * x['host'] / dt, 100 * x['small'] / dt, 1000 * x['compute'] / 8 / x['n'], 1000 * x['fmax'] / x['n']))
    print('     critical stage counts', [critst[g][i] for i in range(8)], ' host gap by critical stage, %% of the group device time', ['%.1f' % (100 * gapst[g][i] / dt) for i in range(8)])
x = collections.Counter()
for g in G:
    for k2, v in G[g].items(): x[k2] += v
dt = 8 * x['wall']
print('all: compute %.1f%%, waiting on the critical forward %.1f%%, transfer %.1f%%, critical host gap %.1f%%, small %.1f%%' % (100 * x['compute'] / dt, 100 * (x['critfwd'] - x['compute']) / dt, 100 * x['transfer'] / dt, 100 * x['host'] / dt, 100 * x['small'] / dt))
