"""Use measured active step times to screen FIFO decode budgets.

Input is a stable30 NumPy file from a run with the desired maximum count,
optionally supplemented by a time-overlapping run on the same stack. This
is a decode-only thought experiment. Users remain in first-token order
at each worker, with requests always ready. No producer, Raiden transfers, KV
capacity, dependency stalls, stalls between clients or burst costs. Thus
model output is for deciding what to test. It is not a client benchmark.
"""

import argparse
from pathlib import Path
from statistics import quantiles
import numpy as np
from stable30 import routed


def fit(data, cap, width=131072):
    curves = {}
    for count in range(1, cap + 1):
        a = data[data[:, 2] == count]
        x = a[:, 3]
        group = x.astype(np.int64) // width
        buckets = []
        for j in sorted(set(group)):
            z = a[group == j]
            if len(z) < 400:
                continue
            # Whole blocks avoid overweighting the longest tails with few turns.
            buckets.append([z[:, 3].mean() / 1e6, z[:, 4].mean(), len(z)])
        if len(buckets) < 3:
            raise ValueError(f"too few supported bins for {count}")
        a, b, w = np.transpose(buckets)
        # Approximate each row count in its observed range with a separate line.
        slope, base = np.polyfit(a, b, 1, w=w**0.5)
        if slope < 0 or base <= 0 or not np.isfinite([slope, base]).all():
            raise ValueError("invalid timing model")
        curves[count] = (float(base), float(slope), float(a[0]), float(a[-1]))
    return curves


def cost(curves, n, tokens):
    base, slope, _, _ = curves[n]
    return base + slope * tokens / 1e6


def holdout(data, count, width=131072):
    """Predict each device group's cycles using other devices from this run.

    Report error on bucket means and on individual steps separately.
    Omit extrapolation. Report how many cycles were kept.
    """
    data = data[data[:, 2] == count]
    workers = np.unique(data[:, 0])
    if len(workers) < 2:
        raise ValueError("at least two workers required")
    for w in workers:
        training = data[data[:, 0] != w].copy()
        training[:, 2] = 1
        base, slope, left, right = fit(training, 1, width)[1]
        test = data[data[:, 0] == w]
        tokens = test[:, 3] / 1e6
        mask = (tokens >= left) & (tokens <= right)
        if not mask.any():
            raise ValueError("no in-range holdout samples")
        err = base + slope * tokens[mask] - test[mask, 4]
        group = test[mask, 3].astype(np.int64) // width
        bins, ids, n = np.unique(group, return_inverse=True, return_counts=True)
        means = np.bincount(ids.reshape(-1), weights=err) / n
        yield (
            int(w),
            int(mask.sum()),
            len(test),
            len(bins),
            np.average(np.abs(means), weights=n),
            np.mean(np.abs(err)),
            np.mean(err),
        )


def saturated(rows, curves, cap, floor, limit, charge, al):
    assert 1 <= floor <= cap and limit >= 0 and charge >= 0 and al > 0
    pending = iter((t.prompt, max(1, t.output - 1), t.rate > 0) for t in rows)
    head = next(pending, None)
    active = []
    simulated = []
    elapsed = 0
    busy = 0
    unsupported = 0
    while active or head is not None:
        kv = sum(q[0] for q in active)
        while head is not None and len(active) < cap:
            prompt, work, rated = head
            if (
                len(active) >= floor
                and limit
                and kv + prompt + (len(active) + 1) * charge > limit
            ):
                break
            active.append([prompt, work, rated, work, elapsed])
            kv += prompt
            head = next(pending, None)
        n = len(active)
        assert n > 0
        dt = min(a[3] for a in active)
        span = dt / al * cost(curves, n, kv) / 1000
        elapsed += span
        busy += span * n
        if not curves[n][2] <= kv / 1e6 <= curves[n][3]:
            unsupported += span
        keep = []
        for t in active:
            t[3] -= dt
            if t[3] > 0:
                keep.append(t)
            elif t[2]:
                simulated.append(t[1] / (elapsed - t[4]))
        active = keep
    assert len(simulated) == sum(t.rate > 0 for t in rows)
    return simulated, elapsed, busy, unsupported


def estimates(groups, curves, caps, al):
    for cap, floor, limit, charge in caps:
        runs = [
            saturated(group, curves, cap, floor, limit, charge, al)
            for group in groups.values()
        ]
        rated = [v for r in runs for v in r[0]]
        span = max(r[1] for r in runs)
        active = sum(r[2] for r in runs) / sum(r[1] for r in runs)
        outside = sum(r[3] for r in runs) / sum(r[1] for r in runs)
        lo = quantiles(rated, n=10, method="inclusive")[0]
        yield (cap, floor, limit, charge, span, lo, active, outside)


def main(p):
    if p.holdout:
        print(
            "file rows withheld-worker in-range total bins mean-bin-MAE step-MAE bias-ms"
        )
        for f, count in zip(p.fit, p.holdout, strict=True):
            for w, kept, total, nb, group, step, bias in holdout(np.load(f), count):
                print(
                    f.stem,
                    count,
                    w,
                    kept,
                    total,
                    nb,
                    *(round(v, 4) for v in (group, step, bias)),
                )
    records = np.concatenate([np.load(f) for f in p.fit])
    curves = fit(records, p.maximum)
    for r, c in curves.items():
        print("curve", r, np.round(c, 4))
    groups, _ = routed(p.name, p.events)
    seeds = [(p.base, p.base, 0, 0)]
    seeds.extend((k, k, 0, 0) for k in range(p.floor, p.maximum + 1) if k != p.base)
    for c in p.limits:
        seeds.extend(
            (k, p.floor, c, p.charge)
            for k in range(p.floor + 1, p.maximum + 1)
            if c > k * p.charge
        )
    print(
        "cap floor limit charge inverse-time-ratio estimated-rate rows extrapolated-time-share"
    )
    for i, (cap, floor, limit, charge, elapsed, lo, busy, tail) in enumerate(
        estimates(groups, curves, seeds, p.al)
    ):
        if not i:
            reference = elapsed
        print(
            cap,
            floor,
            limit,
            charge,
            round(reference / elapsed, 4),
            round(lo, 2),
            round(busy, 3),
            round(tail, 5),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("events", type=Path)
    ap.add_argument("name")
    ap.add_argument("--fit", type=Path, nargs="+", required=True)
    ap.add_argument("--limits", type=int, nargs="+", required=True)
    ap.add_argument("--al", type=float, default=4.05)
    ap.add_argument("--floor", type=int, default=2)
    ap.add_argument("--maximum", type=int, default=4)
    ap.add_argument("--base", type=int, default=3)
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--holdout", type=int, nargs="+", help="one row count per fit file")
    main(ap.parse_args())
