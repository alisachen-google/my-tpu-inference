"""ppstep_burst.py <prefix> <HH:MM:SS.sss from> <seconds>: timeline of the wave steps in a short interval.
Per permute k: completion time; per stage 0..7: 'L' launch and 'A' arrival offsets (ms before the completion), and
the stage's forward in the step (bucket/ms) if any."""
import sys, bisect
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from ppstep_lib import *
pre = sys.argv[1]; A = sec(sys.argv[2]); B = A + float(sys.argv[3])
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
print('time(s)  period  | per stage: launch>arrive before completion (ms) [forward bucket K:ms, launched ms before it ran]')
for k in range(k0, k1):
    c = P[ref][k][0]; out = []
    for d in ORDER:
        t, s0, s, i = P[d][k + off[d]]; ip = P[d][k + off[d] - 1][3]
        fw = [(n, tt - ss, ss - l0) for l0, ss, tt, n in R[d][ip + 1:i] if is_fwd(n)]
        ftxt = ''
        if fw:
            n, dur, qw = fw[0]; ftxt = ' [%s:%3.0f,q%3.0f]' % (n.split('split')[1].split('_')[0], 1000 * dur, 1000 * qw)
        out.append('%4.0f>%3.0f%s' % (1000 * (c - s0), 1000 * (c - s), ftxt))
    print('%8.3f %5.0f | %s' % (c - int(A // 60) * 60, 1000 * (c - P[ref][k - 1][0]), ' | '.join(out)))
