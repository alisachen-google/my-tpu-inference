"""ppstep_wave.py <runs.tsv> <start> <end> [out.tsv]: the hand-off permutes as collectives, and the wave steps
between them.

Permutes are aligned across the 8 devices by index (every device launches the same permutes in the same order),
anchored at the first permute of the window by completion time; the alignment is checked on every permute.
For permute k: arrive_d = when device d's queue reached it (max(launch, previous program's completion));
T_all = max_d arrive_d; transfer = complete - T_all (every device is in the permute); wait_d = T_all - arrive_d.

Wave step k = the interval between the completions of permutes k-1 and k (period p). Each device runs at most one
stage forward in it (f_d, 0 when it has none). Device time of the step 8*p splits into
  compute            sum_d f_d
  slowest-stage gap  sum_d (max_f - f_d)   stages with a smaller chunk, or none, cannot move on before the slowest
  transfer           8 * transfer
  rest               8 * (p - max_f - transfer)   nothing computes on the critical path: host side, small programs
"""
import sys, bisect, collections
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from ppstep_lib import *
f, a, b = sys.argv[1:4]; A, B = sec(a), sec(b); T = B - A
R = load_runs(f); devs = sorted(R)
ORDER = ['0x0x0_TC0', '0x0x0_TC1', '0x1x0_TC0', '0x1x0_TC1', '1x1x0_TC0', '1x1x0_TC1', '1x0x0_TC0', '1x0x0_TC1']
P = {}
for d in devs:
    L = []; rr = R[d]
    for i, (s0, s, t, n) in enumerate(rr):
        # the last stage also runs a tiny sampling kernel, always followed by uniform_; it is not a permute
        if is_ck(n) and not (i + 1 < len(rr) and rr[i + 1][3] == 'uniform_'): L.append((t, s0, s))
    P[d] = L
ref = ORDER[1]
k0 = bisect.bisect_left(P[ref], (A,)); k1 = bisect.bisect_right(P[ref], (B,))
off = {}
for d in devs:
    off[d] = len(P[d]) - len(P[ref])  # aligned from the end of the log
bad = collections.Counter()
for k in range(k0, k1):
    for d in devs:
        if abs(P[d][k + off[d]][0] - P[ref][k][0]) > 0.02: bad[d] += 1
print('permutes in the window %d; index offsets %s; completions more than 20 ms from the reference: %s' % (k1 - k0, {d: off[d] for d in ORDER}, dict(bad)))
F = {d: [(t, s, int(n.split('split')[1].split('_')[0])) for s0, s, t, n in R[d] if is_fwd(n)] for d in devs}
mn = {d: min(x[2] for x in F[d]) for d in devs}
DT = T * len(devs)
tot = collections.Counter(); owns = []; periods = []
out = open(sys.argv[4], 'w') if len(sys.argv) > 4 else None
fi = {d: bisect.bisect_left(F[d], (P[ref][k0 - 1][0],)) for d in devs}
bubble_empty = 0.0; bubble_small = 0.0; nsteps = collections.Counter(); hostk = collections.Counter()
lastarr = collections.Counter(); waitin = 0.0
for k in range(k0, k1):
    cprev = P[ref][k - 1][0]; c = P[ref][k][0]; p = c - cprev
    arr = {d: P[d][k + off[d]][2] for d in devs}; Tall = max(arr.values())
    cmin = min(P[d][k + off[d]][0] for d in devs)
    own = max(0.0, cmin - Tall); own = min(own, p)
    fd = {}
    for d in devs:
        v = 0.0; bk = 0
        while fi[d] < len(F[d]) and F[d][fi[d]][0] <= c + 0.004:
            t, s, sp = F[d][fi[d]]
            if t > cprev - 0.004: v += t - s; bk = sp - mn[d] + 1
            fi[d] += 1
        fd[d] = (v, bk)
    mx = max(v for v, bk in fd.values()); nf = sum(1 for v, bk in fd.values() if v > 0)
    comp = sum(v for v, bk in fd.values())
    tot['compute'] += comp
    be = sum(mx - v for v, bk in fd.values() if v == 0); bs = sum(mx - v for v, bk in fd.values() if v > 0)
    tot['slowest-stage gap: stage has no chunk'] += be; tot['slowest-stage gap: stage has a smaller chunk'] += bs
    tot['transfer'] += 8 * own
    rest = 8 * (p - mx - own)
    key = 'rest: wave step with no forward anywhere' if nf == 0 else 'rest: wave step with a forward'
    tot[key] += rest
    nsteps[nf] += 1; owns.append(own); periods.append(p)
    waitin += sum(Tall - arr[d] for d in devs)
    if out: out.write('%.6f\t%.6f\t%.6f\t%.6f\t%d\t%s\t%s\n' % (c, p, own, mx, nf, ' '.join(str(fd[d][1]) for d in ORDER), ' '.join('%.1f' % (1000 * fd[d][0]) for d in ORDER)))
span = P[ref][k1 - 1][0] - P[ref][k0 - 1][0]
print('wave steps span %.1f s of the %.0f s window; device time by cause (%% of 8 x span):' % (span, T))
for k, v in tot.most_common(): print('   %-46s %6.1f device-s  %5.1f%%' % (k, v, 100 * v / (8 * span)))
print('   sum %.1f%%' % (100 * sum(tot.values()) / (8 * span)))
owns.sort(); n = len(owns)
print('transfer per permute: p10 %.1f ms, median %.1f, p90 %.1f, mean %.1f' % (1000 * owns[n // 10], 1000 * owns[n // 2], 1000 * owns[n * 9 // 10], 1000 * sum(owns) / n))
print('time in permutes waiting for the last device (sum over devices): %.1f%% of device time' % (100 * waitin / (8 * span)))
print('wave steps by number of stages with a forward:', ', '.join('%d: %d' % (i, nsteps[i]) for i in range(9)))
