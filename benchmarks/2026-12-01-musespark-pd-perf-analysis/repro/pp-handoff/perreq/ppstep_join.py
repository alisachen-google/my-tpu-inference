"""ppstep_join.py <prefix of parse output> <start> <end> <out.tsv>: one row per prefill step of the timed phase:
the PP0 batch line joined (by index from the end of the log) with that step's stage forward on each of the 8 devices.
Columns: t_launch0, new_seq, new_tok, cached, host, queue, pend, bootstrap, inflight, bucket, kind, prefix (or -1),
then 8 forward durations ms (stage order), then 8 forward queue waits ms (launch to run start).
kind: F first chunk with a cached prefix (1 seq), C continuation (1 seq, cached 0, pending fell by the step size),
      M several sequences, U one sequence with cached 0 that is not a proven continuation (cold start or unknown)."""
import sys, collections
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from ppstep_lib import *
pre, a, b, out = sys.argv[1:5]; A, B = sec(a), sec(b)
ORDER = ['0x0x0_TC0', '0x0x0_TC1', '0x1x0_TC0', '0x1x0_TC1', '1x1x0_TC0', '1x1x0_TC1', '1x0x0_TC0', '1x0x0_TC1']
R = load_runs(pre + '.runs.tsv')
F = {}
for d in ORDER:
    L = [(s0, s, t, int(n.split('split')[1].split('_')[0])) for s0, s, t, n in R[d] if is_fwd(n)]
    mn = min(x[3] for x in L); F[d] = [(s0, s, t, sp - mn + 1) for s0, s, t, sp in L]
BL = collections.defaultdict(list)
for l in open(pre + '.batch.tsv'):
    x = l.split('\t'); BL[int(x[1])].append([float(x[0])] + [int(v) for v in x[4:]])
for r in range(8):
    n = min(len(BL[r]), len(F[ORDER[r]])); agree = 0
    for k in range(1, n + 1):
        bl = BL[r][-k]; fw = F[ORDER[r]][-k]
        agree += (max(1, -(-bl[2] // 1024)) == fw[3])
    print('rank PP%d: batch lines %d, forwards on %s %d; aligned from the end, bucket agrees on %d of %d' % (r, len(BL[r]), ORDER[r], len(F[ORDER[r]]), agree, n))
rows = []; n = len(BL[0]); nf = {d: len(F[d]) for d in ORDER}
prev = None; prefix = -1
fo = open(out, 'w'); kinds = collections.Counter()
for i in range(n):
    k = n - i  # index from the end
    bl = BL[0][i]
    if k > min(nf.values()): prev = bl; continue
    fw = [F[d][-k] for d in ORDER]
    t, seq, new, cached, hbm, host, running, queue, pend, boot, infl = bl
    if seq == 1 and cached > 0: kind = 'F'; prefix = cached
    elif seq == 1 and cached == 0 and prev is not None and prev[8] - new == pend and prefix >= 0: kind = 'C'; prefix = prefix + prev[2]
    elif seq > 1: kind = 'M'; prefix = -1
    else: kind = 'U'; prefix = -1
    # a continuation is only proven after a single-sequence step; after M or U the chain is unknown
    prev = bl
    if not (A <= fw[0][0] <= B): continue
    kinds[kind] += 1
    fo.write('\t'.join(['%.6f' % fw[0][0]] + [str(v) for v in (seq, new, cached, host, queue, pend, boot, infl, fw[0][3] * 1024, kind, prefix)] + ['%.2f' % (1000 * (x[2] - x[1])) for x in fw] + ['%.2f' % (1000 * (x[1] - x[0])) for x in fw]) + '\n')
print('steps written', sum(kinds.values()), dict(kinds))
