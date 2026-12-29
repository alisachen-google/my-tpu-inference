"""Pair long client turns from the simultaneous 32 and 24 MiB pilots.
Report within-job D-local first-token associations, then contrasts across
jobs. The samples may share decoder steps. No causal effect assumed.
"""

import numpy as np

from aligned29 import BOUNDS, NAMES
from target_mix import extract


def select(name, span):
    lo, hi = span
    turns, _ = extract(name + ".r28")
    lookup = {}
    for key, q in turns.items():
        t = round((q.start % 86400) * 1e6)
        lookup[t] = key if t not in lookup else None
    a = np.load(name + ".brooms29.npy")
    keep = (a[:, 2] >= 1e6 * (lo + 3)) & (a[:, 2] < 1e6 * (hi - 2)) & (a[:, 5] >= 65536)
    return {lookup[r[1]]: r for r in a[keep] if lookup[r[1]] is not None}


def count(name, rows, edges):
    centers = rows[:, 2]
    by_worker = []
    for suffix in ["decode", "decode2"]:
        tr = np.load(name + "." + suffix + ".rank29.npy", mmap_mode="r")
        j = np.arange(1, len(tr))
        j = j[(tr[j, :, 2].min(1) > 0) & (tr[j - 1, :, 2].min(1) > 0)]
        t = tr[j, 0, 0]
        x, y = tr[j, :, 0], tr[j, :, 1]
        draft = (y - x).mean(1)
        core = (y.min(1) - x.max(1)).clip(min=0)
        wall = tr[j, :, 2].max(1) - tr[j - 1, :, 2].max(1)
        prior = tr[j - 1, :, 3].max(1) - tr[j - 1, :, 2].max(1)
        # Drop cycles that touch an idle interval of 100ms in the last column only.
        z = np.stack(
            [
                np.ones(len(t)),
                100 * (core > 4000),
                (core - 1500).clip(min=0),
                draft,
                prior,
                wall * (wall < 1e5),
                wall < 1e5,
            ],
            axis=1,
        )
        accum = np.vstack((np.zeros((1, z.shape[1])), np.cumsum(z, axis=0)))
        by_worker.append(
            np.diff(accum[np.searchsorted(t, centers[:, None] + edges * 1000)], axis=1)
        )
    h = np.stack(by_worker)
    n = np.arange(len(rows))
    return np.stack([h[rows[:, 0], n], h[1 - rows[:, 0], n]], axis=1)


def boot(keys, metric):
    r = np.random.default_rng(829)
    clusters = sorted({k[0] for k in keys})
    w = np.zeros((len(clusters), 2))
    for k, v in zip(keys, metric):
        w[clusters.index(k[0])] += [v, 1]
    boot = w[r.integers(len(w), size=(5000, len(w)))].sum(1)
    return np.percentile(boot[:, 0] / boot[:, 1], [2.5, 97.5])


def test(i, j, *, fresh=False):
    jobs = [NAMES[k] for k in (i, j)]
    maps = [select(NAMES[k], BOUNDS[k]) for k in (i, j)]
    keys = sorted(set(maps[0]) & set(maps[1]))
    keys = [k for k in keys if abs(maps[0][k][4] - maps[1][k][4]) < 256]
    if fresh:
        keys = [k for k in keys if abs(maps[0][k][5] - maps[1][k][5]) < 256]
    print(
        jobs,
        "both fresh",
        len(keys),
        "same new to page",
        sum(abs(maps[0][k][5] - maps[1][k][5]) < 256 for k in keys),
    )
    edges = np.array([-3000, -1500, -1000, -500, 0, 500, 1000])
    studies = []
    for name, lookup in zip(jobs, maps):
        selected = np.array([lookup[k] for k in keys])
        print(
            name,
            "conversations",
            len({k[0] for k in keys}),
            "fresh, prompt, original",
            selected[:, [5, 4, 12]].sum(0),
        )
        studies.append(count(name, selected, edges))
    for l, r in [(2, 3), (1, 4), (0, 4), (4, 6)]:
        contrast = []
        for idx, c in enumerate(studies):
            v = c[:, :, l:r].sum(2)
            z = v.sum(0)
            rate = z[:, 1:5] / z[:, 0:1]
            ms = v[:, :, 2] / 1000
            contrast.append(ms[:, 0] - ms[:, 1])
            print(
                jobs[idx],
                edges[l],
                edges[r],
                "own / other",
                " ".join(f"{a:.2f}/{b:.2f}" for a, b in rate.T),
                "active",
                np.round(z[:, 5] / z[:, 6], 1),
                "excess ms",
                round(contrast[-1].mean(), 2),
            )
        delta = contrast[0] - contrast[1]
        print(
            "paired excess difference ms / turn",
            round(delta.mean(), 2),
            "cluster interval",
            np.round(boot(keys, delta), 2),
        )


if __name__ == "__main__":
    test(3, 4)
    test(0, 1)
    test(3, 4, fresh=True)
    test(0, 1, fresh=True)
