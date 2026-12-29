"""Separate last-rank transitions in two matched TP8 disaggregated arms.

Use the same role indices as in rank_cycle29. Inputs per worker are an
event prefix and TP0 log in gzip format. Pending transfer counts are
observations of the scheduler queue, not a count of active DMAs.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from compare_decodes import queues
from rank_cycle29 import NAMES, features

VARS = [
    "sec",
    "bs",
    "nt",
    "obs",
    "count",
    *NAMES,
    "to_spec",
    "spec",
    "wait",
    "gt1",
    "gt4",
    "ex1",
    "ex4",
    "dex2",
    "dgt4",
    "med",
    "p90",
    "p99",
    "pre",
    "pend",
    "tr",
    "ready",
    "mintr",
    "maxtr",
]
OUT = [
    "bs",
    "nt",
    "pre",
    "pend",
    "tr",
    "ready",
    "last_cycle",
    "target_resid",
    "to_spec",
    "spec",
    "wait",
    "draft_resid",
    "to_target",
    "gt1",
    "gt4",
    "ex1",
    "ex4",
    "dex2",
    "dgt4",
    "med",
    "p90",
    "p99",
]


def data(stub, log, cache):
    p = cache / (stub + ".split29.npy") if cache else None
    if p and p.exists():
        return np.load(p)
    q = queues(log)
    samples = features(stub, include_spec=True)
    rows = []
    for row in samples:
        t = int(row[0])
        logs = q[t]
        if len(logs) != row[3]:
            continue
        transfer = [r[2] for r in logs]
        rows.append((*row, *np.mean(logs, axis=0), min(transfer), max(transfer)))
    a = np.array(rows)
    assert a.shape[1] == len(VARS)
    print(stub, "queue sample verified", len(a), "/", len(samples), flush=True)
    if p:
        np.save(p, a)
    return a


def matched(a, b, start, stop, low, high, keys, policy):
    idx = VARS.index

    def collect(series):
        result = defaultdict(list)
        for row in series:
            s, r, nt, obs = row[:4]
            if not (start <= s < stop and low <= r <= high and obs >= 2):
                continue
            tr = row[idx("tr")]
            lo = row[idx("mintr")]
            hi = row[idx("maxtr")]
            if policy == "idle" and hi != 0:
                continue
            if policy == "busy" and lo < 1:
                continue
            if policy == "deep" and lo < 4:
                continue
            if policy == "quiet" and (hi or row[idx("pend")] or row[idx("ready")]):
                continue
            key = [int(r), int(nt // 262144)]
            if keys >= 1:
                key.append(round(tr))
            if keys >= 2:
                key.append(round(row[idx("pend")]))
            if keys >= 3:
                key.append(round(row[idx("pre")] * 20))
            result[tuple(key)].append(row)
        return result

    l, h = map(collect, (a, b))
    common = sorted(set(l) & set(h))
    if not common:
        return
    wt = np.array([min(len(l[k]), len(h[k])) for k in common])
    print(low, high, "keys", keys, policy, "matched", int(wt.sum()), "cells", len(wt))
    for g in l, h:
        vals = np.average([np.mean(g[k], axis=0) for k in common], weights=wt, axis=0)
        vals[idx("nt")] /= 1e6
        print(" ", *(round(float(vals[idx(k)]), 4) for k in OUT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", nargs=8)
    parser.add_argument("--window", nargs=2, type=int, default=[0, 86400])
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    xs = [data(*args.pairs[i : i + 2], args.cache) for i in range(0, 8, 2)]
    a, b = np.vstack(xs[:2]), np.vstack(xs[2:])
    print("columns", *OUT)
    for lo, hi in [(1, 3), (6, 10), (1, 12), (1, 1), (2, 3), (4, 6)]:
        for cond, k in [
            ("all", 0),
            ("all", 1),
            ("all", 2),
            ("all", 3),
            ("idle", 0),
            ("quiet", 0),
            ("busy", 1),
            ("deep", 1),
        ]:
            matched(a, b, *args.window, lo, hi, k, cond)


if __name__ == "__main__":
    main()
