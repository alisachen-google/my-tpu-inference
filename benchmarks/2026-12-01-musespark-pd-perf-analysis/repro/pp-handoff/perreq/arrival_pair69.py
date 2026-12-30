"""Event study around the PP0 checkpoint, a proxy for transfer completion.

Compare two windows on the same continuous execution interval, then compare
large vs small incoming transfers. No native DMA start/end times are inferred.
Each eligible release is a single observation regardless of decode step count.
Measurements in overlapping windows are correlated. Resampling whole time
blocks is a sensitivity check, not a confidence statement about future runs.
"""

import argparse
import json
from pathlib import Path
import numpy as np

DEFAULT = (-0.95, -0.45, 0.10, 0.60)
LONG = (-1.4, -0.4, 0.15, 1.15)


def eligible(r, releases):
    """Single-chunk candidates for which the first checkpoint is near release."""
    t = r[:, 4]
    z = np.sort(releases[:, 0])
    if not len(z):
        raise ValueError("empty release trace")
    i = np.searchsorted(z, t)
    near = (i < len(z)) & (z[i.clip(max=len(z) - 1)] < t + 0.025)
    return (
        (r[:, 5] >= 131072)
        & (r[:, 8] >= 0)
        & (r[:, 8] <= 8192)
        & (r[:, 1] >= t - 0.01)
        & near
    )


def events(rows, cycles, releases, window=DEFAULT, opposite=False):
    """No live stream, program, or batch change is allowed across the interval."""
    win = np.asarray(window)
    if win.shape != (4,) or not win[0] < win[1] <= win[2] < win[3]:
        raise ValueError("bad windows")
    use = eligible(rows, releases)
    out = []
    for g in (0, 1):
        data = cycles[cycles[:, 0] == g]
        if len(data) < 2:
            continue
        # Stable rows from stable30 carry (D, time, rows, prompt sum, cycle,
        # target, draft, gaps, draft-program id, target-program id).
        mid = data[:, 1] + data[:, 4] * 0.0005
        if np.any(np.diff(mid) <= 0):
            raise ValueError("unordered cycles")
        boundaries = np.sort(rows[rows[:, 3] == g, 1:3].ravel())
        ix = np.flatnonzero(use & (rows[:, 3] == (1 - g if opposite else g)))
        marks = rows[ix, 4, None] + win
        edges = np.searchsorted(mid, marks)
        safe = (
            np.diff(np.searchsorted(boundaries, marks[:, [0, 3]]), axis=1).ravel() == 0
        )
        for idx, (a, b, c, d) in zip(ix[safe], edges[safe]):
            if b - a < (win[1] - win[0]) * 20 or d - c < (win[3] - win[2]) * 20:
                continue
            z = data[a:d]
            if len(z) < 2:
                continue
            if not np.all(z[:, 2:4] == z[0, 2:4]) or not np.all(z[:, 8:] == z[0, 8:]):
                continue
            if np.any(abs(np.diff(z[:, 1]) - z[:-1, 4] * 0.001) > 2e-6):
                continue
            # First-to-last occupied step must also cover both edges to
            # within one step duration. Partial stable stretches are rejected.
            t = rows[idx, 4]
            if (
                z[0, 1] - z[0, 4] * 0.001 > t + win[0]
                or z[-1, 1] + z[-1, 4] * 0.002 < t + win[-1]
            ):
                continue
            pre = data[a:b, 4:8].mean(0)
            post = data[c:d, 4:8].mean(0)
            out.append(
                [
                    t,
                    g,
                    rows[idx, 10],
                    z[0, 2],
                    z[0, 3],
                    rows[idx, 5],
                    rows[idx, 8],
                    rows[idx, 9],
                    b - a,
                    d - c,
                    *pre,
                    *post,
                    rows[idx, 7],
                ]
            )
    return np.asarray(out, float).reshape((-1, 19))


def match(a):
    """Pair within one decoder, exact batch, nearby time and active length.

    Greedy minimum-cost disjoint matches. A match cannot see either outcome.
    """
    ii = np.flatnonzero(a[:, 2] >= 512)
    jj = np.flatnonzero(a[:, 2] <= 32)
    if not len(ii) or not len(jj):
        return np.empty((0, 2), int)
    x, y = a[ii, None, :], a[None, jj, :]
    clock = np.abs(x[:, :, 0] - y[:, :, 0])
    row = x[:, :, 3] == y[:, :, 3]
    role = x[:, :, 1] == y[:, :, 1]
    ctx = np.abs(x[:, :, 4] - y[:, :, 4]) / np.maximum(x[:, :, 4], y[:, :, 4])
    ds = np.abs(x[:, :, 5] - y[:, :, 5]) / np.maximum(x[:, :, 5], y[:, :, 5])
    new = np.abs(x[:, :, 6] - y[:, :, 6])
    source = (x[:, :, 18] > 0) == (y[:, :, 18] > 0)
    allowed = row & role & (clock <= 300) & (ctx <= 0.25) & (ds <= 0.5) & (new <= 4096)
    cost = clock / 300 + ctx / 0.25 + ds / 0.5 + new / 4096 + 0.5 * (~source)
    r, c = np.nonzero(allowed)
    used = set()
    pairs = []
    for k in np.argsort(cost[r, c], kind="stable"):
        i, j = ii[r[k]], jj[c[k]]
        if i in used or j in used:
            continue
        used.update((i, j))
        pairs.append((i, j))
    return np.asarray(pairs, int).reshape(-1, 2)


def report(a):
    delta = a[:, 10:14] - a[:, 14:18]
    out = {}
    for name, m in [("big", a[:, 2] >= 512), ("small", a[:, 2] <= 32)]:
        out[name + "_n"] = int(m.sum())
        if m.any():
            out[name + "_delta"] = delta[m].mean(0).round(4).tolist()
            out[name + "_cycles"] = a[m, 8:10].sum(0).astype(int).tolist()
            out[name + "_ms"] = a[m][:, [10, 14]].mean(0).round(4).tolist()
            out[name + "_pages"] = float(np.median(a[m, 2]))
            out[name + "_zero"] = int((a[m, 7] == 0).sum())
    if out["big_n"] and out["small_n"]:
        out["difference"] = (
            (delta[a[:, 2] >= 512].mean(0) - delta[a[:, 2] <= 32].mean(0))
            .round(4)
            .tolist()
        )
    pairs = match(a)
    i, j = pairs.T
    out["pairs"] = len(i)
    if len(i):
        change = delta[i] - delta[j]
        out["matched"] = change.mean(0).round(4).tolist()
        out["med_clock"] = round(float(np.median(abs(a[i, 0] - a[j, 0]))), 2)
        out["positive"] = int((change[:, 0] > 0).sum())
        out["med_context_gap"] = round(
            float(np.median(abs(a[i, 4] - a[j, 4]) / np.maximum(a[i, 4], a[j, 4]))), 3
        )
    return out


def block_check(tables, reps=5000, block=120):
    """Resample large-event time blocks within run after fixed matching."""
    rng = np.random.default_rng(690)
    stats = np.zeros((reps, 5))
    all_d = []
    blocks = 0
    for a in tables:
        i, j = match(a).T
        if not len(i):
            continue
        delta = a[:, 10:14] - a[:, 14:18]
        change = delta[i] - delta[j]
        all_d.append(change)
        t = (a[i, 0] // block).astype(int)
        groups = np.array(
            [[int((t == k).sum()), *change[t == k].sum(0)] for k in np.unique(t)]
        )
        blocks += len(groups)
        sample = rng.integers(len(groups), size=(reps, len(groups)))
        stats += groups[sample].sum(1)
    if not all_d:
        return {}
    raw = np.concatenate(all_d)
    return dict(
        pairs=len(raw),
        blocks=blocks,
        mean=raw.mean(0).round(4).tolist(),
        positive=int((raw[:, 0] > 0).sum()),
        interval=np.percentile(stats[:, 1:] / stats[:, :1], [2.5, 97.5], axis=0)
        .round(4)
        .tolist(),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names", nargs="+")
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--clock", type=Path, required=True)
    args = cli.parse_args()
    for name, win, other in [
        ("main", DEFAULT, False),
        ("opposite", DEFAULT, True),
        ("long", LONG, False),
    ]:
        examples = []
        for item in args.names:
            with np.load(args.clock / (item + ".69.npz")) as data:
                a = events(
                    data["rows"],
                    np.load(args.cache / (item + ".stable.npy")),
                    data["releases"],
                    win,
                    other,
                )
            print(name, item, json.dumps(report(a)))
            examples.append(a)
        print(name, "combined", json.dumps(block_check(examples)))
