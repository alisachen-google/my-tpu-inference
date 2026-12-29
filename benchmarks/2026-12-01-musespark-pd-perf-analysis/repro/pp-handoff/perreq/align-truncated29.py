"""Keep the common head of an interrupted PP8 attempt where bookending at the tail would mis-pair ranks. Reject ambiguous sequences."""

import sys
from collections import Counter, defaultdict

from ppstep_lib import fwd_list, is_fwd, load_runs

from trip29 import ORDER

pre, out = sys.argv[1:]
bl = defaultdict(list)
for row in open(pre + ".batch.tsv"):
    x = row.split()
    bl[int(x[1])].append(max(1, -(-int(x[5]) // 1024)))
r = load_runs(pre + ".runs.tsv")
cut = min(len(bl[i]) for i in range(8))
assert cut > 500 and all(bl[i][:cut] == bl[0][:cut] for i in range(8))
off = {}
for i, t in enumerate(ORDER):
    fw = fwd_list(r[t])
    v_min = min(x[3] for x in fw)
    f = [x[3] + 1 - v_min for x in fw]
    v = bl[i]
    (off[t],) = [k for k in range(len(f) - len(v) + 1) if f[k : k + len(v)] == v]
    print(t, len(f), len(v), off[t], len(f) - len(v) - off[t])
# Discard unverified tails per track and keep startup forwards for their split minima.
seen = Counter()
with open(out + ".runs.tsv", "w") as f:
    for row in open(pre + ".runs.tsv"):
        t, _, _, _, k = row.rstrip("\n").split("\t")
        if is_fwd(k):
            seen[t] += 1
            if seen[t] > cut + off[t]:
                continue
        f.write(row)
seen = Counter()
with open(out + ".batch.tsv", "w") as f:
    for row in open(pre + ".batch.tsv"):
        t = row.split()[1]
        seen[t] += 1
        if seen[t] <= cut:
            f.write(row)
print("verified", cut)
