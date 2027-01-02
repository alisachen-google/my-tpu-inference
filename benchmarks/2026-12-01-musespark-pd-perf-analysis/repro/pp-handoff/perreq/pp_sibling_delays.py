"""Sensitivity check for sibling decode delays on one shared prefill worker.

Pair within a single run by similar routing times and prompt lengths, with
one-to-one maximum cardinality then minimum scaled L1 distance. No output
or latency outcomes enter the cost. The optional residual work constraint
is downstream of dispatch. This is a descriptive check, not a randomized test.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from pp_decode_clocks import paths


def match(a, b, dt, tokens, work):
    def diff(i):
        return abs(a[:, i, None] - b[None, :, i])

    keep = (diff(13) <= dt) & (diff(8) <= tokens) & (diff(14) == 0)
    cost = diff(13) / dt + diff(8) / tokens
    if work:
        keep &= diff(9) <= work
        cost += diff(9) / work
    i, j = linear_sum_assignment(np.where(keep, cost, 4 * (1 + min(cost.shape))))
    mask = keep[i, j]
    return a[i[mask]], b[j[mask]]


def compare(name, y):
    for group, subset in (("all", y), ("routed_hot", y[y[:, 1] >= 5])):
        a, b = [subset[subset[:, 0] == k] for k in (0, 1)]
        for dt, tokens in ((2, 16384), (5, 32768), (10, 65536)):
            for work in (None, 2048):
                x, z = match(a, b, dt, tokens, work)
                if not len(x):
                    continue
                v = x - z
                row = dict(
                    name=name,
                    group=group,
                    d0=len(a),
                    d1=len(b),
                    max_dt=dt,
                    max_prompt=tokens,
                    max_uncached=work,
                    pairs=len(v),
                    mean_abs_dt=round(abs(v[:, 13]).mean(), 6),
                    prompt_diff=round(v[:, 8].mean(), 3),
                    uncached_diff=round(v[:, 9].mean(), 3),
                )
                for key, diff in zip(
                    ("route_offer", "offer_bootstrap", "bootstrap_admit", "admit_first", "ttft"),
                    [*v[:, 4:8].T, v[:, 3:8].sum(1)],
                ):
                    row[key + "_diff_avg_s"] = round(np.mean(diff), 6)
                    row[key + "_diff_med_s"] = round(np.median(diff), 6)
                    row[key + "_d0_longer"] = int((diff > 0).sum())
                yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("router", type=Path)
    parser.add_argument("cri", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    y, _, _ = paths(a.name, a.router, a.cri, 1, 2, 0.0)
    rows = list(compare(a.name, y))
    with a.out.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
