"""ppstep_ckwait.py <prefix> <start> <end>: split the device time inside hand-off permutes.
For permute k and device d the run is [arrive_d, complete]. [T_all, complete] is the transfer (every device in).
[arrive_d, T_all] is waiting for the last device d*; that interval is split by what d* was doing in it: running a
stage forward, running a small program, or nothing in flight (its host had not launched). Also by whether d* is
upstream (earlier stage) or downstream of d."""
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
ref = ORDER[1]; off = {d: len(P[d]) - len(P[ref]) for d in devs}
k0 = bisect.bisect_left(P[ref], (A,)); k1 = bisect.bisect_right(P[ref], (B,))
span = P[ref][k1 - 1][0] - P[ref][k0 - 1][0]; DT = 8 * span
tot = collections.Counter(); updown = collections.Counter(); ck_total = 0.0
for k in range(k0, k1):
    arr = {d: P[d][k + off[d]][2] for d in devs}
    dstar = max(arr, key=arr.get); Tall = arr[dstar]
    c = {d: P[d][k + off[d]][0] for d in devs}
    for d in devs: ck_total += c[d] - arr[d]
    tot['transfer (every device in the permute)'] += sum(max(0.0, c[d] - Tall) for d in devs)
    # d*'s activity between its previous permute and its arrival
    i0 = P[dstar][k + off[dstar] - 1][3]; i1 = P[dstar][k + off[dstar]][3]
    segs = [(s, t, 'F' if is_fwd(n) else 'S') for s0, s, t, n in R[dstar][i0 + 1:i1]]
    for d in devs:
        if d == dstar: continue
        lo, hi = arr[d], Tall
        if hi <= lo: continue
        f = sum(max(0.0, min(hi, t) - max(lo, s)) for s, t, kd in segs if kd == 'F')
        sm = sum(max(0.0, min(hi, t) - max(lo, s)) for s, t, kd in segs if kd == 'S')
        # d* may still be inside its previous permute (which completes for all at once), count as nothing in flight
        idle = (hi - lo) - f - sm
        tot['waiting: the last device runs a stage forward'] += f
        tot['waiting: the last device runs a small program'] += sm
        tot['waiting: the last device has nothing in flight (host)'] += idle
        updown['upstream' if ORDER.index(dstar) < ORDER.index(d) else 'downstream'] += hi - lo
print('device time in hand-off permutes: %.1f%% of device time (8 x %.0f s)' % (100 * ck_total / DT, span))
for k, v in tot.most_common(): print('   %-58s %5.1f%% of device time  (%4.1f%% of the permute time)' % (k, 100 * v / DT, 100 * v / ck_total))
w = sum(updown.values())
print('   waiting on a device of an earlier stage %.1f%%, of a later stage %.1f%% (of the waiting)' % (100 * updown['upstream'] / w, 100 * updown['downstream'] / w))
