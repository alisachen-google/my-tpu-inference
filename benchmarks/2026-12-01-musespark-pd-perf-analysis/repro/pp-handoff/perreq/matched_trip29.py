"""Standardize small PP steps by observable work in both surroundings.

Each stratum gets weight min(n_small, n_after_large). These are descriptive
means over common support. C prefixes are inferred from pending lengths.
The optional service control is a sensitivity analysis, since device time
can itself depend on surrounding work. No step times add across requests.
"""

import collections
import sys
from statistics import fmean
from trip29 import measure


def match(rows, controls):
    bins = collections.defaultdict(lambda: [[], []])
    prev = collections.deque(maxlen=7)
    for r in rows:
        prior = list(prev)
        prev.append(r)
        if len(prior) != 7 or prior[0][0] + 7 != r[0] or r[1] != 1 or r[3] != 1:
            continue
        if r[2] not in ("F", "C") or r[17] < 0:
            continue
        if r[8] != 1 and r[8] < 4:
            continue
        key = (r[2], (r[4] - 1) // 128, r[17] // 8192)
        if controls:
            key += (int(r[10] // 50), int(r[7] > 0), int(r[6] > 0))
        bins[key][int(r[8] >= 4)].append(r)
    pairs = [(min(map(len, b)), b) for b in bins.values() if all(b)]
    n = sum(w for w, _ in pairs)
    print("strict" if controls else "basic", n, len(pairs), end=" ")
    if n == 0:
        print()
        return
    for c in (0, 1):
        sums = [
            sum(w * fmean(x[i] for x in b[c]) for w, b in pairs) / n
            for i in (4, 17, 9, 10, 11, 12, 13, 14, 15)
        ]
        print(*(round(x, 1) for x in sums), end=" | " if c == 0 else "\n")


if __name__ == "__main__":
    print(
        "weight, bins, then new, prefix, elapsed, service, PP0 wait, busy, late, other, overlap by group"
    )
    for base in sys.argv[1:]:
        rows, fail = measure(base)
        print(base, len(rows), dict(fail))
        for controls in [False, True]:
            match(rows, controls)
