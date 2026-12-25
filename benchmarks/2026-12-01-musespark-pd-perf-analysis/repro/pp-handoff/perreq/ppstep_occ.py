"""ppstep_occ.py <prefix> <start> <end>: how full is the pipeline, and why not fuller.
For consecutive stage-0 forwards i-1, i: the number of permutes stage 0 completed between them (1 = the chunk
entered in the very next wave step), split by whether work was left after step i-1 (pending-token of step i-1 > 0:
the rest of a chunked prompt, or a queued request)."""
import sys, bisect, collections
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from ppstep_lib import *
pre, a, b = sys.argv[1:4]; A, B = sec(a), sec(b)
d0 = '0x0x0_TC0'
R = load_runs(pre + '.runs.tsv')[d0]
BL = [[float(l.split('\t')[0])] + [int(v) for v in l.split('\t')[4:]] for l in open(pre + '.batch.tsv') if l.split('\t')[1] == '0']
ev = [(t, 'F' if is_fwd(n) else 'P', s0, s) for s0, s, t, n in R if is_fwd(n) or is_ck(n)]
fi = [i for i, e in enumerate(ev) if e[1] == 'F']
off = len(fi) - len(BL)
hist = collections.defaultdict(collections.Counter); gapt = collections.defaultdict(float); n = collections.Counter()
extra_perm = collections.Counter()
for j in range(max(1, off), len(fi)):
    i0, i1 = fi[j - 1], fi[j]
    if not (A <= ev[i1][0] <= B): continue
    prev = BL[j - 1 - off]; cur = BL[j - off]
    np_ = i1 - i0 - 1  # permutes between the two forwards
    key = 'work left after the previous step (pending > 0)' if prev[8] > 0 else 'nothing left after the previous step'
    hist[key][min(np_, 14)] += 1; n[key] += 1
    # time from the previous forward's completion to this forward's launch
    gapt[key] += ev[i1][2] - ev[i0][0]
    extra_perm[key] += np_ - 1
for key in hist:
    print('%s: %d steps; permutes between consecutive stage-0 forwards: %s; extra (empty) wave steps %d; mean time from the previous forward completing to this one being launched %.0f ms' % (key, n[key], ', '.join('%d: %d' % (k, v) for k, v in sorted(hist[key].items())), extra_perm[key], 1000 * gapt[key] / n[key]))
