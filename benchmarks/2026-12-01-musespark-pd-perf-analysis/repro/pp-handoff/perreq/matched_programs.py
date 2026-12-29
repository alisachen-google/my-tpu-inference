"""Balance one-second means by running rows and approximate active context.

Supply reference AGG seconds and one or more decode workers. Each output
row gives total weight, then AGG and P/D estimates for context in millions,
active rows, target duration, draft duration and start-to-start cycle in ms.
This uses the verified split-to-row relation of the reported runs only."""

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def one(raw, agg, unit, strict, no_p):
    groups = defaultdict(list)
    for row in raw:
        t, run, nt, nsplit, split, purity, n, has_p, target, draft, spec, cycle, obs = (
            row
        )
        bs = round(run)
        if not (1 <= bs <= 12 and nt > 0 and n >= 30):
            continue
        if strict and (nsplit != 1 or purity < 1 or obs < 2):
            continue
        if not strict and (purity < 0.85 or abs(run - bs) > 0.25):
            continue
        if split != (bs + 1 if agg else 2 * bs + 1):
            continue
        if no_p and has_p:
            continue
        groups[bs, int(nt / unit)].append((nt / 1e6, run, target, draft, cycle))
    return groups


def compare(a, b, unit, strict, no_p):
    groups = [one(raw, i == 0, unit, strict, no_p) for i, raw in enumerate([a, b])]
    keys = sorted(set(groups[0]) & set(groups[1]))
    weights = {k: min(len(g[k]) for g in groups) for k in keys}
    print(
        "bin strict no_p common cells balanced seconds",
        unit,
        strict,
        no_p,
        len(keys),
        sum(weights.values()),
    )
    if not keys:
        return
    for label, kset in [("all", keys), ("6-10", [k for k in keys if 6 <= k[0] <= 10])]:
        if not kset:
            continue
        acc = []
        for g in groups:
            means = {k: [st.fmean(v) for v in zip(*g[k])] for k in kset}
            acc.append(
                [
                    sum(weights[k] * means[k][i] for k in kset)
                    / sum(weights[k] for k in kset)
                    for i in range(5)
                ]
            )
        print(
            label,
            sum(weights[k] for k in kset),
            *[tuple(round(x, 4) for x in row) for row in acc],
        )


def main():
    aa, bb, *rest = [json.loads(Path(f).read_text()) for f in sys.argv[1:]]
    for b in rest:
        bb.extend(b)
    for width in (131072, 262144, 524288):
        for strict in (True, False):
            compare(aa, bb, width, strict, True)
    compare(aa, bb, 262144, True, False)


if __name__ == "__main__":
    main()
