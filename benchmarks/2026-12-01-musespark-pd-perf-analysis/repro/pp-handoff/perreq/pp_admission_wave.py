"""Attribute paired, first-admission queue intervals to PP0 device activity.

Accounting is per waiting request and may include the same work multiple
times. A PP7 dependency is the overlap of a gap before submitting more work
with the oldest required return still outstanding. Correlation alone does
not show that the dependency caused the gap. Only include intervals between
adjacent, aligned forwards. Requires a checked PP depth for the input runs.
"""

import argparse
from pathlib import Path
import json
import numpy as np
from loop_gaps29 import rows
from pp_admission_stages import side, match


def bands(items):
    out = []
    for x in items:
        a = x["begin"] - x["svc"]
        b = x["begin"]
        end = x["end"]
        mid = min(end, b + x["host_gap"])
        z = min(mid, b + x["tail"])
        if not a <= b <= z <= mid <= end:
            raise ValueError("Time ordering")
        if out and a < out[-1][1] - 2e-6:
            raise ValueError("Overlapping bands")
        service = 0 if x["tokens"] >= 4096 else 1
        for left, right, label in (
            (a, b, service),
            (b, z, 2),
            (z, mid, 3 if x["slot"] == 0 else 4),
            (mid, end, 5),
        ):
            if left < right:
                out.append(
                    [left, right, label, x["tokens"] if left == a and right == b else 0]
                )
    if len(out) < 1:
        raise ValueError("No bands")
    return np.asarray(out, float)


def occupancy(arr, lo, hi):
    if not lo <= hi:
        raise ValueError("Negative interval")
    start = np.searchsorted(arr[:, 1], lo, side="right")
    stop = np.searchsorted(arr[:, 0], hi, side="left")
    part = arr[start:stop]
    weights = (np.minimum(hi, part[:, 1]) - np.maximum(lo, part[:, 0])).clip(min=0)
    counts = np.bincount(part[:, 2].astype(int), weights, minlength=6)
    if abs(counts.sum() - (hi - lo)) > 1e-5:
        return None
    touch = part[(part[:, 2] < 2) & (weights > 0)]
    return np.r_[counts, len(touch), touch[:, 3].sum(), hi - lo]


def profile(n, args):
    turns, obs, w, r = side(n, (args.clocks, args.routes, args.scratch, args.first))
    selected = match(w, r, args.slack)
    b = bands(rows(str(args.steps / n), depth=args.depth))
    out = {}
    for k, (wait, *_) in selected.items():
        lo = w[k][0] % 86400
        x = occupancy(b, lo, lo + wait)
        if x is not None:
            out[k] = x
    print(n, len(b), len(selected), len(out))
    return turns, obs, out


def summarize(keys, x, y, seed=149):
    if not keys:
        return {}
    arr = np.array([[d[k] for k in keys] for d in (x, y)], float)
    ids, idx = np.unique([k[0] for k in keys], return_inverse=True)
    sums = np.zeros((len(ids), arr.shape[2]))
    np.add.at(sums, idx, arr[1] - arr[0])
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=4000)
    draws = (w @ sums) / (w @ np.bincount(idx))[:, None]
    return dict(
        n=len(keys),
        sessions=len(ids),
        mean=arr.mean(1).round(5).tolist(),
        diff=(arr[1] - arr[0]).mean(0).round(5).tolist(),
        ci=np.percentile(draws, [2.5, 97.5], axis=0).round(5).tolist(),
    )


def run(args):
    (u, a, x), (v, b, y) = [profile(n, args) for n in args.names]
    lo = max(min(t.start for t in q.values()) for q in (u, v))
    hi = min(max(t.end for t in q.values()) for q in (u, v))
    if lo >= hi:
        raise ValueError("No shared window")
    keys = sorted(
        t
        for t in x.keys() & y.keys()
        if all(lo <= q[t].start and q[t].end <= hi and q[t].rate > 0 for q in (u, v))
    )
    fixed = [
        t
        for t in keys
        if a[t][1].received == b[t][1].received
        and a[t][1].held == b[t][1].held
        and a[t][2:] == b[t][2:]
    ]
    big = [t for t in fixed if a[t][1].received > 8192]
    print(
        "P0 >=4096, P0 <4096, exposed PP7, no outstanding, other unsubmitted, submitted, touches, tokens of touched batches, duration"
    )
    for label, subset in [("all", keys), ("fixed", fixed), ("large", big)]:
        print(label, json.dumps(summarize(subset, x, y)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clocks", "routes", "scratch", "first", "steps"):
        p.add_argument(k, type=Path)
    p.add_argument("names", nargs=2)
    p.add_argument("--depth", type=int, required=True)
    p.add_argument("--slack", type=float, default=0.06)
    run(p.parse_args())
