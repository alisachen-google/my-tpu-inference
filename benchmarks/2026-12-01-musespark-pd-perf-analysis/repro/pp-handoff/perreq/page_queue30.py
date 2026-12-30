"""Join the CC80 TP8 schedule boundaries and per-second queue samples.

Run after rank_cycle29.py and rank_queue29.py with --cache . for both.
Use the same working directory for the .rank29.npy inputs. Set BASE to
the parent of stall/ containing raw .decode{,2}.gz PJRT server logs.
Use --extract to read logs and calculate the schedule boundaries.
"""
import argparse
from collections import defaultdict

import numpy as np

from fused_pd29 import HEADER, match, standard
from pjrt_submission29 import compare, parse

METRICS = [
    "pend", "tr", "ready", "bs", "nt", "wall", "main", "draft",
    "before_d", "d_before_scheduling", "d_scheduling", "d_submitted",
    "d_first", "d_skew",
]


def shifts(workers, window, width, rows):
    """Average within each decoder before pooling using the smaller sample count."""
    groups = defaultdict(list)
    for worker, samples in enumerate(workers):
        for obs in samples:
            sec, bs, nt, count = obs[:4]
            if not (window[0] <= sec < window[1] and rows[0] <= bs <= rows[1]):
                continue
            if count < 2:
                continue
            key = worker, int(bs), int(nt // width), round(obs[HEADER.index("tr")])
            groups[key].append(obs)
    pairs, weights = [], []
    for entries in groups.values():
        x = np.array(entries)
        pend = x[:, HEADER.index("pend")]
        low, high = x[pend <= 5], x[pend >= 10]
        if len(low) and len(high):
            pairs.append([low.mean(axis=0), high.mean(axis=0)])
            weights.append(min(len(low), len(high)))
    if not weights:
        return 0, 0, []
    means = np.average(pairs, axis=0, weights=weights)
    return len(pairs), sum(weights), [dict(zip(HEADER, r, strict=True)) for r in means]


def report(labels, groups):
    for label, g in zip(labels, groups, strict=True):
        print(label, *(round(float(g[k]), 4) for k in METRICS))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("names", nargs=2, help="SP+EP followed by PP")
    ap.add_argument("--window", nargs=2, type=int, default=(82635, 85758))
    ap.add_argument("--extract", action="store_true")
    args = ap.parse_args()
    arms = {}
    for name in args.names:
        arms[name] = []
        for role in ["decode", "decode2"]:
            stub = name + "." + role
            if args.extract:
                parse(stub)
                np.save(stub + ".submit29.npy", compare(stub))
                standard(stub)
            x = np.load(stub + ".boundaries29.npy")
            assert x.shape[1] == len(HEADER) and np.all(np.isfinite(x))
            arms[name].append(x)
    print("Arm", *METRICS)
    for rows in [(1, 3), (4, 8), (1, 8)]:
        weight, means = match(
            [np.vstack(a) for a in arms.values()], *rows, args.window, queue_keys=2
        )
        print("Across arms, rows", rows, "weight", weight)
        if weight:
            report(arms, means)
        for width in (262144, 131072, 524288):
            for name, workers in arms.items():
                cells, weight, means = shifts(workers, args.window, width, rows)
                print(name, "width", width, "cells", cells, "weight", weight)
                if weight:
                    report(["pend<=5", "pend>=10"], means)


if __name__ == "__main__":
    main()
