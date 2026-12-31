"""Pair stable blocks of three vs four q8 rows. Offline diagnosis only.

Pairs do not share a block. Match within one worker and one job only.
All blocks have a fixed stream count and a fixed total prompt length, with
neighboring cycles at most 100 ms apart. Timestamps and windows in seconds,
cycle durations in ms, total prompt length in tokens. A match does not
control the longest prompt or per-stream skew. Use one stable30 file per
job with both three- and four-stream observations (q8 only).
"""

import sys
from pathlib import Path
import numpy as np


def blocks(x):
    if x.ndim != 2 or x.shape[1] != 10 or not np.all(np.isfinite(x)):
        raise ValueError("Require finite stable30 records")
    if not len(x):
        return np.empty((0, 9))
    cuts = (
        np.flatnonzero(
            (x[1:, 0] != x[:-1, 0])
            | (x[1:, 2] != x[:-1, 2])
            | (x[1:, 3] != x[:-1, 3])
            | (np.diff(x[:, 1]) > 0.1)
            | (np.diff(x[:, 1]) <= 0)
        )
        + 1
    )
    rows = []
    for a in np.split(x, cuts):
        if a[0, 2] in (3, 4) and len(a) >= 8:
            rows.append([*np.median(a[:, :8], axis=0), len(a)])
    return np.asarray(rows).reshape(-1, 9)


def pairs(b, window, width):
    if not np.isfinite([window, width]).all() or min(window, width) <= 0:
        raise ValueError("positive calipers required")
    if b.ndim != 2 or b.shape[1] != 9 or not np.all(np.isfinite(b)):
        raise ValueError("Require finite blocks")
    aa, bb = b[b[:, 2] == 3], b[b[:, 2] == 4]
    edges = []
    for i, r in enumerate(aa):
        d = np.abs(bb[:, 1] - r[1])
        t = np.abs(bb[:, 3] - r[3])
        for j in np.flatnonzero((bb[:, 0] == r[0]) & (d <= window) & (t <= width)):
            edges.append((t[j] / width + d[j] / window, i, j))
    used_a = set()
    used_b = set()
    match = []
    for _, i, j in sorted(edges):
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            match.append([aa[i], bb[j]])
    return np.asarray(match).reshape(-1, 2, 9)


def summary(m):
    if not len(m):
        return
    a, b = m[:, 0], m[:, 1]
    x = np.median((b - a)[:, 3:8], axis=0)
    print(
        len(m),
        "median dt, abs length delta",
        round(np.median(np.abs(b[:, 1] - a[:, 1])), 2),
        int(np.median(np.abs(b[:, 3] - a[:, 3]))),
        "d length, cycle, target, draft, transitions",
        x.round(4).tolist(),
        "target faster",
        round(np.mean(b[:, 5] < a[:, 5]), 3),
    )


if __name__ == "__main__":
    for f in sys.argv[1:]:
        x = blocks(np.load(Path(f)))
        print(Path(f).name, int(sum(x[:, 2] == 3)), int(sum(x[:, 2] == 4)))
        for win, w in ((120, 32768), (60, 16384), (240, 65536)):
            summary(pairs(x, win, w))
