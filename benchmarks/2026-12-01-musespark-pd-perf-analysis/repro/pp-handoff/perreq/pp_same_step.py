"""Compare PP stage durations at matching observed single-sequence shapes.

Input rows come from ppstep_join.py. Match the inferred prefix, actual
new token count, compiled bucket and first vs continuation. Each step
can enter at most one pair per contrast. Only report aggregate metrics.
Queue waits are launch-to-device intervals and can overlap across stages.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def steps(rows, start, stop):
    bins = defaultdict(list)
    for line in rows:
        parts = line.split()
        if len(parts) != 28:
            raise ValueError("Expected one eight-stage step")
        t = float(parts[0])
        if start <= t < stop and parts[10] in ("F", "C"):
            prefix = int(parts[11])
            bucket, new = int(parts[9]), int(parts[2])
            if prefix < 0 or int(parts[1]) != 1 or not 0 < new <= bucket:
                raise ValueError("Invalid single-step dimensions")
            values = np.array([float(v) for v in parts[12:]])
            if not np.isfinite(values).all() or np.min(values[:8]) < 0:
                raise ValueError("Invalid duration")
            bins[parts[10], prefix, new, bucket].append((t, values))
    return bins


def join(left, right, tol):
    if tol < 0:
        raise ValueError("Negative time tolerance")
    pairs = []
    for key in sorted(set(left) & set(right)):
        a, b = left[key], right[key]
        d = sorted(
            (abs(t - s), i, j)
            for i, (t, _) in enumerate(a)
            for j, (s, _) in enumerate(b)
            if abs(t - s) <= tol
        )
        used = set()
        taken = set()
        for gap, i, j in d:
            if i in used or j in taken:
                continue
            used.add(i)
            taken.add(j)
            pairs.append((gap, a[i][1], b[j][1]))
    return pairs


def report(data):
    if not data:
        return dict(n=0)
    delta, x, y = zip(*data)
    out = dict(n=len(data), median_gap=float(np.median(delta)))
    for k, z in (("left", x), ("right", y), ("difference", np.array(y) - np.array(x))):
        arr = np.array(z)
        out[k] = dict(
            mean=np.round(arr.mean(0), 4).tolist(),
            median=np.round(np.median(arr, axis=0), 4).tolist(),
        )
    for key, func in (
        ("mean_step", lambda v: v.mean(1)),
        ("max_step", lambda v: v.max(1)),
        ("mean_wait", lambda v: v.mean(1)),
    ):
        sl = slice(8, 16) if key == "mean_wait" else slice(0, 8)
        a, b = [func(np.array(g)[:, sl]) for g in (x, y)]
        out[key] = [round(float(v), 5) for v in (a.mean(), b.mean(), np.median(b - a))]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs=2, type=Path)
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--stop", type=float, required=True)
    p.add_argument("--max-gap", type=float, nargs="+", default=[180, 60])
    args = p.parse_args()
    groups = [
        steps(path.read_text().splitlines(), args.start, args.stop)
        for path in args.inputs
    ]
    print("known", *[sum(map(len, g.values())) for g in groups])
    for gap in args.max_gap:
        print(gap, json.dumps(report(join(*groups, gap)), allow_nan=False))
