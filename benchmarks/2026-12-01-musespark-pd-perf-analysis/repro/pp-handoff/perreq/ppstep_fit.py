"""ppstep_fit.py <steps.tsv>: stage forward time (mean of the six middle stages, ms) against the padded bucket, the
real new tokens and the context (prefix) of the step, for single-sequence steps with a known prefix (kinds F, C)."""
import sys, collections
rows = []
for l in open(sys.argv[1]):
    x = l.rstrip('\n').split('\t')
    seq, new, cached, host, queue, pend, boot, infl, bucket = [int(v) for v in x[1:10]]
    kind = x[10]; prefix = int(x[11]); f = [float(v) for v in x[12:20]]
    rows.append((seq, new, bucket, kind, prefix, sum(f[1:7]) / 6, f))
print('all steps: mean forward per stage %.1f ms; by bucket:' % (sum(r[5] for r in rows) / len(rows)))
by = collections.defaultdict(list)
for r in rows: by[r[2]].append(r)
for b in sorted(by):
    v = by[b]; print('  bucket %5d: steps %5d, mean new tokens %6.0f, mean forward %6.1f ms (stage 0 %6.1f), %5.1f us per new token' % (b, len(v), sum(r[1] for r in v) / len(v), sum(r[5] for r in v) / len(v), sum(r[6][0] for r in v) / len(v), 1000 * sum(r[5] for r in v) / sum(r[1] for r in v)))
known = [r for r in rows if r[3] in 'FC']
pb = [0, 16384, 32768, 65536, 131072, 262144, 10**9]
def pbin(p): return next(i for i in range(len(pb) - 1) if pb[i] <= p < pb[i + 1])
print('single-sequence steps with a known prefix: %d. Mean forward ms (count) by bucket (rows) and prefix (columns: <16K, <32K, <64K, <128K, <256K, more):' % len(known))
T = collections.defaultdict(list)
for r in known: T[(r[2], pbin(r[4]))].append(r[5])
for b in sorted({k[0] for k in T}):
    print('  %5d: ' % b + '  '.join(('%6.1f (%4d)' % (sum(T[(b, i)]) / len(T[(b, i)]), len(T[(b, i)]))) if T[(b, i)] else '      -      ' for i in range(len(pb) - 1)))
print('bucket 1024 only, by real new tokens (rows) and prefix (columns):')
T = collections.defaultdict(list)
tb = [0, 257, 513, 769, 1025]
for r in known:
    if r[2] == 1024: T[(next(i for i in range(4) if tb[i] <= r[1] < tb[i + 1]), pbin(r[4]))].append(r[5])
for i in range(4):
    print('  new %4d-%4d: ' % (tb[i], tb[i + 1] - 1) + '  '.join(('%6.1f (%4d)' % (sum(T[(i, j)]) / len(T[(i, j)]), len(T[(i, j)]))) if T[(i, j)] else '      -      ' for j in range(len(pb) - 1)))
# least squares per bucket: f = a_b + s * new * prefix  (shared s), on steps with full buckets only
import math
full = [r for r in known if r[1] > r[2] - 64]
# solve for a_b (per bucket) and s by alternating closed form: s from pooled within-bucket regression
num = den = 0.0; mb = {}
for b in sorted({r[2] for r in full}):
    v = [r for r in full if r[2] == b]
    if len(v) < 8: continue
    mx = sum(r[1] * r[4] for r in v) / len(v); my = sum(r[5] for r in v) / len(v); mb[b] = (mx, my, len(v))
    num += sum((r[1] * r[4] - mx) * (r[5] - my) for r in v); den += sum((r[1] * r[4] - mx) ** 2 for r in v)
s = num / den
print('pooled within-bucket slope: %.3e ms per (new token x prefix token); intercepts a_b = mean - s * mean(new x prefix):' % s)
for b, (mx, my, n) in mb.items(): print('  bucket %5d: a = %6.1f ms (n=%d), %.1f us per row' % (b, my - s * mx, n, 1000 * (my - s * mx) / b))
