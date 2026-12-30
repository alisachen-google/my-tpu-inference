"""Compare rank-zero and last-rank PP and unified decode intervals.

For a stable second, retain adjacent target launches with the same compiled
program, exactly one between-target draft on every rank and no included
prefill. The target launches must be in that second on TC0. Match seconds
by running rows and estimated active KV, with each worker counted separately.
Intervals are observed PJRT timing including queues, transfers and barriers.
An early rank can appear to finish before all others start.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import orjson

from load_programs import read_events

NAMES = [
    "tc0_cycle",
    "target",
    "draft",
    "pre_last",
    "post_last",
    "previous_target",
    "excess2",
    "draft4",
    "no_overlap",
    "last_cycle",
    "target_resid",
    "to_draft",
    "draft_resid",
    "to_target",
    "min_draft",
    "slow_skew",
    "after_target_long",
]


def features(stub, include_spec=False):
    agg = stub.endswith(".unified")
    c = np.load(stub + ".rank29.npy", mmap_mode="r")
    pref = "cmp-" + stub
    event = read_events(pref + ".events.gz")
    marker = "ops_L1933_split" if agg else "unquant_"
    tm = np.array(
        [
            (int(t % 86400000000), int(n.split("split", 1)[1].split("_", 1)[0]))
            for t, n, d in event
            if n.startswith(marker)
        ],
        dtype=np.int64,
    )
    del event
    n = len(c)
    aligned = np.zeros(n, dtype=bool)
    k = np.zeros(n, dtype=np.int64)
    at = np.searchsorted(tm[:, 0], c[:, 0, 2])
    valid = np.flatnonzero((at < len(tm)) & (c[:, :, 2].min(1) > 0))
    aligned[valid] = tm[at[valid], 0] == c[valid, 0, 2]
    k[aligned] = tm[at[aligned], 1]
    assert aligned.sum() > 0.95 * len(c), (stub, aligned.sum(), len(c))
    if agg:
        assert (k[aligned, None] == c[aligned, :, 4]).all()
    z = c[:, 0, 2] // 1000000
    i = np.flatnonzero(
        aligned[:-1]
        & aligned[1:]
        & (k[:-1] == k[1:])
        & (z[:-1] == z[1:])
        & (at[1:] == at[:-1] + 1)
    )
    if agg:
        # A prefill before target i is outside the interval we measure.
        # A prefill between target i and i+1 interrupts it.
        i = i[np.all(c[i + 1, :, 5] > 0, axis=1)]
    j = i + 1
    a, b = c[i, :, 2], c[i, :, 3]
    u, v, w = c[j, :, 0], c[j, :, 1], c[j, :, 2]
    assert np.all(a <= b) and np.all(b <= u) and np.all(u <= v) and np.all(v <= w)
    dur = v[:, 0] - u[:, 0]
    pre = np.minimum(dur, u.max(1) - u[:, 0])
    previous = np.minimum(dur, (b.max(1) - u[:, 0]).clip(min=0))
    features = (
        np.column_stack(
            (
                w[:, 0] - a[:, 0],
                b[:, 0] - a[:, 0],
                dur,
                pre,
                dur - pre,
                previous,
                (dur - 2000).clip(min=0),
                1000 * (dur > 4000),
                1000 * (v.min(1) < u.max(1)),
                w.max(1) - a.max(1),
                b.max(1) - a.max(1),
                u.max(1) - b.max(1),
                v.max(1) - u.max(1),
                w.max(1) - v.max(1),
                (v - u).min(1),
                1000 * (np.ptp(u, axis=1) > 2000),
                1000 * (previous > 2000),
            )
        )
        / 1e3
    )
    assert np.allclose(features[:, 9], features[:, 10:14].sum(1))
    if include_spec:
        assert not agg
        x, y = c[i, :, 4], c[i, :, 5]
        assert np.all(b <= x) and np.all(x <= y) and np.all(y <= u)
        tail = u.max(1) - y.max(1)
        features = np.column_stack(
            (
                features,
                np.column_stack(
                    (
                        x.max(1) - b.max(1),
                        y.max(1) - x.max(1),
                        tail,
                        1000 * (tail > 1000),
                        1000 * (tail > 4000),
                        np.maximum(tail - 1000, 0),
                        np.maximum(tail - 4000, 0),
                        np.maximum(v.max(1) - u.max(1) - 2000, 0),
                        1000 * (v.max(1) - u.max(1) > 4000),
                    )
                )
                / 1000,
            )
        )
        assert np.allclose(features[:, 11], features[:, 17:20].sum(1))
    raw = orjson.loads(Path(pref + ".avg29").read_bytes())
    stamps = z[i]
    assert np.all(np.diff(stamps) >= 0)
    # Compile order changes target ids. Infer a per-worker offset only
    # when every stable, populated observation supports the same value.
    offset = 1
    if not agg:
        offsets = {
            split - 2 * round(run)
            for sec, run, nt, unique, split, purity, num, *_ in raw
            if 1 <= round(run) <= 12 and nt > 0 and unique == purity == 1 and num >= 30
        }
        if offsets == {0}:
            offset = 0
        elif offsets != {1}:
            raise ValueError(f"{stub}: inconsistent target program offsets {offsets}")
    seconds = []
    for sec, run, nt, unique, split, purity, num, has_prefill, *rest in raw:
        bs = round(run)
        if not (
            1 <= bs <= 12
            and nt > 0
            and unique == purity == 1
            and num >= 30
            and split == (bs + 1 if agg else 2 * bs + offset)
        ):
            continue
        lo, hi = np.searchsorted(stamps, [sec, sec + 1])
        if hi - lo < 25:
            continue
        if np.any(k[i[lo:hi]] != split):
            continue
        arr = features[lo:hi]
        quantiles = np.percentile(arr[:, 19], [50, 90, 99]) if include_spec else ()
        seconds.append(
            (sec, bs, float(nt), rest[-1], len(arr), *arr.mean(axis=0), *quantiles)
        )
    print(
        stub,
        "aligned",
        aligned.sum(),
        "to",
        len(c),
        "cycles",
        len(i),
        "stable sec",
        len(seconds),
        "stable cycles",
        sum(u[4] for u in seconds),
        flush=True,
    )
    return np.array(seconds)


def groups(seconds, bs_range, obs, unit, window):
    table = defaultdict(list)
    for row in seconds:
        s, bs, nt, num = row[:4]
        if not (
            bs_range[0] <= bs <= bs_range[1]
            and num >= obs
            and window[0] <= s < window[1]
        ):
            continue
        table[int(bs), int(nt / unit)].append(row)
    return table


def compare(left, right, bs_range, obs, unit, window=(0, 86400)):
    groups1, groups2 = [groups(q, bs_range, obs, unit, window) for q in (left, right)]
    common = sorted(set(groups1) & set(groups2))
    weights = np.array([min(len(groups1[k]), len(groups2[k])) for k in common])
    if not common:
        return
    print(
        "match",
        bs_range,
        obs,
        unit,
        window,
        "weighted seconds",
        int(weights.sum()),
        "cells",
        len(common),
    )
    for g in (groups1, groups2):
        row = np.average(
            [np.mean(g[k], axis=0) for k in common], axis=0, weights=weights
        )
        print(
            " ",
            round(row[1], 2),
            round(row[2] / 1e6, 4),
            *[round(float(q), 4) for q in row[5:]],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", nargs=2)
    parser.add_argument("--window", type=int, nargs=2, default=(0, 86400))
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()

    def obtain(x):
        p = args.cache / (x + ".features29.npy") if args.cache else None
        if p and p.exists():
            return np.load(p)
        data = features(x)
        if p:
            np.save(p, data)
        return data

    left, right = [np.vstack([obtain(x) for x in arm.split(",")]) for arm in args.arm]
    print("rows KV_M", *NAMES)
    for lo, hi in [(6, 10), (4, 6), (7, 10), (1, 12), (1, 3)]:
        for obs, unit in [(2, 262144), (1, 131072), (1, 524288)]:
            compare(left, right, (lo, hi), obs, unit, args.window)


if __name__ == "__main__":
    main()
