"""Intersect allocator replay with measured, stable TP cycles.

Counts are opportunities on modelled page IDs, not device instructions.
Only include interior refills in the 15 dispatched global layers. Skip
the next request's prologue, partial groups and the output tail. The
denominator includes the prompt pages of all 62 attention layers.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from link98 import align
from ring_work96 import per_request


def weights(rows, cyc, n):
    """Count each active request once per stable cycle in the selected shape."""
    w = np.zeros(len(rows), dtype=np.int64)
    metrics = []
    for d in (0, 1):
        idx = np.flatnonzero((rows[:, 3] == d) & (rows[:, 2] > rows[:, 1]))
        r = rows[idx]
        a = cyc[(cyc[:, 0] == d) & (cyc[:, 2] == n)]
        t = np.sort(a[:, 1])
        delta = np.diff(np.searchsorted(t, r[:, 1:3], side="left"), axis=1)[:, 0]
        w[idx] = delta
        # Every timestamp must have exactly the compiled row count and
        # summed prompt length. Do not average away off-by-one errors.
        b = np.column_stack((np.ones(len(idx)), r[:, 5])).astype(np.int64)
        e = np.r_[r[:, 1], r[:, 2]]
        i = np.argsort(e, kind="stable")
        m = np.r_[b, -b][i].cumsum(axis=0)
        z = np.searchsorted(e[i], a[:, 1], side="right") - 1
        ok = (z >= 0) & np.all(m[z] == a[:, 2:4], axis=1)
        if not ok.all():
            print("missing state", n, d, len(a) - ok.sum(), len(a))
            t = np.sort(a[ok, 1])
            w[idx] = np.diff(np.searchsorted(t, r[:, 1:3], side="left"), axis=1)[:, 0]
        metrics.append((len(a), int(ok.sum())))
    assert w.sum() == sum(k for j, k in metrics) * n
    return w, metrics


def report(rows, cycles, groups, cur, n):
    pairs, _ = align(rows, groups)
    order = sorted(pairs)
    assert [j for j, d, i in order] == list(range(len(rows)))
    if not 4 <= n <= 16:
        yield dict(n=int(n), skip="outside Q8 wide request range")
        return
    w, coverage = weights(rows, cycles, n)
    p = rows[:, 5].astype(np.int64)
    full, swa = per_request(p)
    denom = (full + swa) @ w
    for ratio, flag in sorted(set((k[0], k[1]) for k in cur)):
        if (ratio, flag, 0) not in cur or (ratio, flag, 1) not in cur:
            continue
        m = np.array([cur[ratio, flag, d]["rows"][i] for j, d, i in order])
        assert (m[:, 2] == p).all() and (m[:, 1] == rows[:, 12]).all()
        v = w @ m
        eligible, fused, pairs2 = v[4:7]
        assert fused <= eligible <= v[12] and 2 * fused <= pairs2 <= 2 * eligible
        hot = sum(cur[ratio, flag, d]["alloc"].get("rebind", 0) for d in (0, 1))
        # Report the changes relative to whole-page starts in the global
        # and SWA read rings only. No changes to bytes transferred.
        yield dict(
            n=int(n),
            steps=coverage,
            ratio=ratio,
            contig=flag,
            rebind=hot,
            all_starts=int(denom),
            eligible=int(eligible),
            groups4=int(fused),
            pairs2=int(pairs2),
            coverage=round(fused / eligible, 5),
            prologue=round(v[9] / v[8], 5),
            all4=round(v[13] / v[12], 5),
            eligible_share=round(eligible * 4 * 15 / denom, 5),
            pair_reduction=round(pairs2 * 15 / denom, 5),
            reduction=round(fused * 3 * 15 / denom, 5),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("counts", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("clock", type=Path)
    p.add_argument("inputs", type=Path)
    args = p.parse_args()
    items = {}
    for line in args.counts.read_text().splitlines():
        x = json.loads(line)
        k = (x["ratio"], x["contig"], x["worker"])
        run = items.setdefault(x["run"], {})
        assert k not in run
        run[k] = x
    for name, cur in sorted(items.items()):
        rows = np.load(args.clock / (name + ".69.npz"))["rows"]
        cycles = np.load(args.cache / (name + ".stable.npy"))
        groups = json.loads((args.inputs / (name + ".d98")).read_bytes())
        n = 1 + np.bincount(cycles[:, 2].astype(int), weights=cycles[:, 5])[1:].argmax()
        for x in report(rows, cycles, groups, cur, n):
            print(json.dumps(dict(run=name, **x)))
