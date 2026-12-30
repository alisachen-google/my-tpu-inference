"""Compare adjacent decode programs in stable30 samples from the same worker.

One vote per contiguous interval of stable requests. Match exactly on worker,
time block and coarse total prompt tokens, without reusing intervals. Report
median differences only. This does not identify a causal effect of swapping a
kernel. The distribution of lengths within a group can differ.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np


def intervals(rows, minimum=5):
    # Worker, time, count and total prompt length. Keep the median of each
    # contiguous run to avoid giving a single long request hundreds of votes.
    split = np.any(np.diff(rows[:, [0, 2, 3]], axis=0) != 0, axis=1)
    gap = 1000 * np.diff(rows[:, 1]) - rows[:-1, 4]
    starts = np.r_[0, np.flatnonzero(split | (np.abs(gap) > 0.001)) + 1]
    kept = []
    for i, j in zip(starts, np.r_[starts[1:], len(rows)]):
        if j - i >= minimum:
            kept.append(np.median(rows[i:j, :8], axis=0))
    return np.array(kept, dtype=float).reshape(-1, 8)


def pairs(data, a, b, width, seconds):
    assert a < b and seconds > 0 and width > 0
    groups = defaultdict(lambda: ([], []))
    for i, row in enumerate(data):
        w, t, count, tokens = row[:4]
        if count in (a, b):
            groups[w, int(t // seconds), int(tokens // width)][int(count == b)].append(
                i
            )
    for left, right in groups.values():
        # Greedily minimize token distance, then time. No timing outcome is
        # used in pairing. Pairs in each bin have disjoint source intervals.
        edges = sorted(
            (abs(data[i, 3] - data[j, 3]), abs(data[i, 1] - data[j, 1]), i, j)
            for i in left
            for j in right
        )
        used = set()
        for _, _, i, j in edges:
            if i not in used and j not in used:
                used.update((i, j))
                yield i, j


def show(x, y):
    d = x - y
    print(
        "pairs",
        len(d),
        "abs prompt delta",
        round(np.median(abs(d[:, 3]))),
        "prompt delta",
        round(np.median(d[:, 3])),
        "cycle/target/draft/pause delta ms",
        np.median(d[:, 4:8], axis=0).round(3),
        "slower share",
        round(np.mean(d[:, 4] > 0), 3),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", type=Path)
    ap.add_argument("a", type=int)
    ap.add_argument("b", type=int)
    ap.add_argument("--width", type=int, default=65536)
    ap.add_argument("--seconds", type=int, default=600)
    ap.add_argument("--minimum", type=int, default=5)
    p = ap.parse_args()
    data = intervals(np.load(p.file), p.minimum)
    ids = list(pairs(data, p.a, p.b, p.width, p.seconds))
    print(p.file.stem, p.a, p.b, len(data), "intervals")
    if ids:
        x, y = data[np.asarray(ids).T]
        for w in np.unique(x[:, 0]):
            ix = x[:, 0] == w
            print("worker", int(w), end=" ")
            show(x[ix], y[ix])
        print("total", end=" ")
        show(x, y)
