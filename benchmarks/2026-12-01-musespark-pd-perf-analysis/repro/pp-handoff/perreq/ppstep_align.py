"""ppstep_align.py <runs.tsv>: do the devices launch the same stage forwards and hand-off permutes (aligned from the
end of the log), and in what order does one chunk reach them (stage order)?"""
import sys, collections
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from ppstep_lib import *
R = load_runs(sys.argv[1])
F = {d: fwd_list(R[d]) for d in R}; P = {d: permutes(R[d]) for d in R}
devs = sorted(R)
for d in devs:
    mn = min(x[3] for x in F[d]) if F[d] else -1
    print(d, 'forwards', len(F[d]), 'min split', mn, 'permutes', len(P[d]), 'all custom kernels', sum(1 for x in R[d] if is_ck(x[3])))
N = 12000
spread = sorted(max(P[d][-k][2] for d in devs) - min(P[d][-k][2] for d in devs) for k in range(1, N + 1))
print('permute k from the end: completion spread over devices: median %.3f ms, p99 %.3f ms, max %.3f ms (n=%d)' % (1000 * spread[N // 2], 1000 * spread[int(N * .99)], 1000 * spread[-1], N))
M = 6000
lag = {d: 0.0 for d in devs}; same = 0
mn = {d: min(x[3] for x in F[d]) for d in devs}
for k in range(1, M + 1):
    t0 = min(F[d][-k][1] for d in devs)
    for d in devs: lag[d] += F[d][-k][1] - t0
    same += len({F[d][-k][3] - mn[d] for d in devs}) == 1
print('last %d forwards: same bucket on all devices at the same index from the end: %d' % (M, same))
for d in sorted(devs, key=lambda d: lag[d]): print('  ', d, 'mean lag of the forward start behind the first device %.1f ms' % (1000 * lag[d] / M))
