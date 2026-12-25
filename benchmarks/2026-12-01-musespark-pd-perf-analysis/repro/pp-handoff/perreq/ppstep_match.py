"""ppstep_match.py <runs.tsv> <start> <end>: how far apart do the 8 devices complete the same permute? For each
custom-kernel completion on the reference device, the nearest custom-kernel completion on every other device."""
import sys, bisect, collections
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from ppstep_lib import *
f, a, b = sys.argv[1:4]; A, B = sec(a), sec(b)
R = load_runs(f); devs = sorted(R); ref = '0x0x0_TC1'
C = {d: [t for s0, s, t, n in R[d] if is_ck(n) and (t - s) > 0.002] for d in devs}
h = collections.Counter(); n = 0
for d in devs:
    print(d, 'custom kernels longer than 2 ms in window', sum(1 for t in C[d] if A <= t <= B))
for t in C[ref]:
    if not (A <= t <= B): continue
    n += 1; w = 0.0
    for d in devs:
        L = C[d]; i = bisect.bisect_left(L, t); c = [abs(L[j] - t) for j in (i - 1, i) if 0 <= j < len(L)]
        w = max(w, min(c))
    h[min(7, int(w * 1000).bit_length())] += 1
print('worst nearest-completion distance over the 8 devices, ms bins (<1, <2, <4, <8, <16, <32, <64, more):', [h[i] for i in range(8)], 'of', n)
