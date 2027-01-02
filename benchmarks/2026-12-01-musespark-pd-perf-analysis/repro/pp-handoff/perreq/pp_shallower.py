"""Sensitivity only. Feed adjacent PP stages to an idealized TP group.

Use observed first-stage issue times, full input order and per-step costs.
No sharded TP kernel is executed and no client or decode feedback is modeled.
"""

import argparse
import csv
from pathlib import Path

import numpy as np


def derive(v):
    host, start, end, prev = v.transpose(2, 0, 1)
    assert np.all(start >= prev)
    np.testing.assert_allclose(end[:-1], prev[1:], atol=1e-6, rtol=0)
    need = np.column_stack([host[:, 0], end[:, :7]])
    need[12:, 0] = np.maximum(need[12:, 0], end[:-12, 7])
    lag = start - np.maximum(prev, need)
    assert np.min(lag[12:]) >= -1e-6
    return host[:, 0], end, end - start, lag


def cases():
    yield 8, 12, "sum", 1.0
    for pp in [4, 2]:
        for credits in [pp + 4, 12]:
            for residual in ["max", "sum"]:
                for factor in [1, 1.05, 1.10, 1.15, 1.20, 1.25, 1.50]:
                    yield pp, credits, residual, factor


def replay(v, pp, credits, residual, factors):
    launch, end, cost, lag = derive(v)
    # The PP8 baseline must reproduce every timestamp after initialization.
    group = 8 // pp
    old = end[:, group - 1 :: group]
    assert 8 % pp == 0 and pp <= credits <= 12 and residual in ("sum", "max")
    # Scale 1 means exactly linear TP speedup on the merged service.
    work = cost.reshape(len(v), pp, group).mean(2)
    gap = getattr(lag.reshape(len(v), pp, group), residual)(axis=2)
    step = work[:, :, None] * np.array(factors)[None, None, :] + gap[:, :, None]
    arr = np.repeat(old[:, :, None], len(factors), axis=2)
    for i in range(12, len(v)):
        due = np.maximum(launch[i], arr[i - credits, -1])
        for j in range(pp):
            due = np.maximum(due, arr[i - 1, j]) + step[i, j]
            arr[i, j] = due
    if pp == 8:
        np.testing.assert_allclose(arr[:, :, 0], end, atol=1e-6, rtol=0)
    return arr[:, -1, :]


def run(stages, mass, n):
    v = np.load(stages / (n + ".stages.npz"))["v"]
    a = np.load(stages / "strict" / (n + ".ext.npz"))["ages"]
    valid = np.load(mass / (n + ".edge.mass.npz"))["valid"]
    ix = a[valid, 1].astype(int)
    ref = v[:, 7, 2]
    ix = ix[(ix >= 12) & (ref[ix] > ref[0] + 300) & (ref[ix] < ref[-1] - 300)]
    assert len(ix) > 0
    params = list(cases())
    for pp, credits, mode in dict.fromkeys(p[:3] for p in params):
        factors = [p[3] for p in params if p[:3] == (pp, credits, mode)]
        finals = replay(v, pp, credits, mode, factors)
        for k, factor in enumerate(factors):
            earlier = ref[ix] - finals[ix, k]
            yield dict(
                run=n,
                pp=pp,
                tp=8 // pp,
                inflight=credits,
                residual=mode,
                relative_to_ideal=factor,
                n=len(ix),
                avg_advance_ms=earlier.mean() * 1000,
                median_advance_ms=np.median(earlier) * 1000,
                p10_advance_ms=np.quantile(earlier, 0.10) * 1000,
                p90_advance_ms=np.quantile(earlier, 0.90) * 1000,
                earlier_pct=100 * (earlier > 0.001).mean(),
                later_pct=100 * (earlier < -0.001).mean(),
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("stages", "mass", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("names", nargs="+")
    args = ap.parse_args()
    rows = [r for name in args.names for r in run(args.stages, args.mass, name)]
    with (args.out / "PP8_BUBBLE_SHALLOW_JAN02.csv").open("w") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    k: round(x, 6) if isinstance(x, (float, np.floating)) else x
                    for k, x in r.items()
                }
            )
