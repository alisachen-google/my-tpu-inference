"""ppstep_relay.py <prefix> <start> <end>: host launch times of the same permute on the 8 stages.
For permutes whose last-arriving device had nothing in flight before its launch (host-bound), the lag of each stage's
launch behind the previous stage's launch of the same permute, and behind stage 1 (stage 0 launches its permute after
its forward, the others before theirs)."""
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
lag = collections.defaultdict(list); n = 0; shown = 0
mono = 0
for k in range(k0, k1):
    arr = [P[d][k + off[d]][2] for d in ORDER]; L = [P[d][k + off[d]][1] for d in ORDER]
    r = max(range(8), key=lambda i: arr[i])
    prevc = R[ORDER[r]][P[ORDER[r]][k + off[ORDER[r]]][3] - 1][2]
    if L[r] <= prevc + 0.0005: continue  # device-bound
    n += 1
    for i in range(2, 8): lag[i].append(L[i] - L[i - 1])
    lag['7-1'].append(L[7] - L[1]); lag['crit'].append(r)
    mono += all(L[i] >= L[i - 1] for i in range(2, 8))
    if shown < 6 and r == 7:
        shown += 1; print('  example permute launch times after stage 1, ms:', ' '.join('%6.1f' % (1000 * (x - L[1])) for x in L), '| previous permute completed at %.1f' % (1000 * (P[ref][k - 1][0] - L[1])))
med = lambda v: sorted(v)[len(v) // 2]
print('host-bound permutes: %d; launches in stage order 1..7: %d' % (n, mono))
for i in range(2, 8): print('  stage %d launches %.1f ms (median; p90 %.1f) after stage %d' % (i, 1000 * med(lag[i]), 1000 * sorted(lag[i])[len(lag[i]) * 9 // 10], i - 1))
print('  stage 7 after stage 1: median %.1f ms, p90 %.1f' % (1000 * med(lag['7-1']), 1000 * sorted(lag['7-1'])[n * 9 // 10]))
# all permutes: launch lag stage 7 - stage 1
allv = sorted(P[ORDER[7]][k + off[ORDER[7]]][1] - P[ORDER[1]][k][1] for k in range(k0, k1))
print('all permutes: stage 7 launch after stage 1: p10 %.1f, median %.1f, p90 %.1f ms' % (1000 * allv[len(allv) // 10], 1000 * allv[len(allv) // 2], 1000 * allv[len(allv) * 9 // 10]))
