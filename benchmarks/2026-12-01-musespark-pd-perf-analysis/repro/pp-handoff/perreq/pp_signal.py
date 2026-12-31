"""Can P's prior admissions identify the D that currently lacks a ready row?

A retrospective signal check, not a scheduler simulation. A booted request
is not necessarily schedulable. Windows are fixed on the time axis. Only
earlier PP0 markers predict a D, while the label is a past TP0 queue sample.
"""

from pathlib import Path
import argparse
import json
import numpy as np
from pp_prefill_demand import queue


def by_rank(x, col, t, n):
    v = x[np.argsort(x[:, col], kind="stable")]
    r = np.searchsorted(v[:, col], t, side="left")
    p = np.r_[0, np.cumsum(1 - 2 * v[:, 0])]
    return p[r] - p[np.maximum(0, r - n)]


def recent(x, col, t, seconds):
    return by_rank(x, col, t, len(x)) - by_rank(x, col, t - seconds, len(x))


def scores(x, t):
    # Positive sign predicts D0 needs work. No D counters in these features.
    count = by_rank(x, 3, t, len(x)) - by_rank(x, 4, t, len(x))
    vals = {"boot-unfinished": count}
    for n in (1, 2, 4, 8, 16):
        vals["fewer-checkpoints-" + str(n)] = -by_rank(x, 4, t, n)
        vals["more-boot-" + str(n)] = by_rank(x, 3, t, n)
    for sec in (2, 5, 10):
        vals["fewer-checkpoints-sec-" + str(sec)] = -recent(x, 4, t, sec)
        vals["net-wait-sec-" + str(sec)] = recent(x, 3, t, sec) - recent(x, 4, t, sec)
    for col in [4, 3]:
        last = []
        for r in (0, 1):
            stamps = np.sort(x[x[:, 0] == r, col])
            i = np.searchsorted(stamps, t, side="left")
            last.append(np.r_[np.zeros(1), stamps][i])
        vals["older-" + str(col)] = last[1] - last[0]
    return vals


def labels(g, cap, t, max_age):
    states = [queue(q, t, max_age) for q in g]
    valid = states[0][0] & states[1][0]
    needs = []
    queued = []
    for _, (run, _, tr, ready) in states:
        needs.append(valid & (run < cap) & (ready == 0) & (tr > 0))
        queued.append(valid & (ready > 0))
    return (needs[0] & queued[1]).astype(int) - (needs[1] & queued[0]).astype(int)


def evaluate(x, g, cap, age, lookahead=0):
    start = x[:, 1].min() + 60
    stop = x[:, 5].max() - 60 - lookahead
    t = np.arange(start, stop, 0.05)
    v = []
    for r in (0, 1):
        local = x[x[:, 0] == r]
        v.append(
            [by_rank_count(local, 3, t) - by_rank_count(local, c, t) for c in (4, 6)]
        )
    usable = (v[0][0] > 0) & (v[1][0] > 0)
    both = (v[0][1] > 0) & (v[1][1] > 0)
    now = labels(g, cap, t + lookahead, age)
    features = scores(x, t)
    out = {}
    for label, mask in (("all", usable), ("large", both)):
        types = now[mask]
        row = {
            "case": [int(mask.sum()), int(np.sum(types == 1)), int(np.sum(types == -1))]
        }
        for k, values in features.items():
            d = values[mask]
            row[k] = [int(np.sum(y)) for y in (d * types > 0, d * types < 0, d != 0)]
        out[label] = row
    return out


def by_rank_count(x, col, t):
    return np.searchsorted(np.sort(x[:, col]), t, side="left")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path, nargs="+")
    p.add_argument("--cap", type=int, default=4)
    a = p.parse_args()
    for path in a.source:
        z = np.load(path)
        out = {
            d: evaluate(z["x"], [z["q0"], z["q1"]], a.cap, 0.5, d) for d in (0, 1, 3, 6)
        }
        print(path.name.split(".")[0], json.dumps(out))
