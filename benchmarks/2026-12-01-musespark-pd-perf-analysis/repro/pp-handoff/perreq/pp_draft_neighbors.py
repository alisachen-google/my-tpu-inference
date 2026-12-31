"""Compare slow draft cycles with near-in-time cycles on the same decode worker.

Input arrays come from cycle_service86 and queue_snapshots87. Windows may
overlap and controls can be reused. This describes timing, not a causal effect.
No request content or identifiers are read.
"""

from pathlib import Path
import argparse
import numpy as np


def eligible(cycles, queue, start, stop, cap, max_age):
    stamp, ms, r, s = cycles[:, :4].T
    if not (
        len(queue) and (np.diff(queue[:, 0]) >= 0).all() and (np.diff(stamp) > 0).all()
    ):
        raise ValueError("expected chronological snapshots and cycles")
    snap = np.searchsorted(queue[:, 0], stamp, side="left") - 1
    valid = (
        (stamp >= start)
        & (stamp + ms * 0.001 <= stop)
        & (r == cap)
        & (s == cap)
        & (ms < 100)
        & (snap >= 0)
        & ((stamp - queue[snap, 0]) <= max_age)
    )
    group = np.digitize(queue[snap, 2], [1, 4, 8])
    return valid, group


def centered(cycles, mask, radius):
    if radius < 0 or len(mask) != len(cycles):
        raise ValueError("invalid radius or mask")
    if len(mask) < 2 * radius + 1:
        return np.zeros(len(mask), dtype=bool)
    ok = np.lib.stride_tricks.sliding_window_view(mask, 2 * radius + 1).all(1)
    if radius:
        strict = np.abs(np.diff(cycles[:, 0]) - cycles[:-1, 1] / 1000) < 1e-6
        ok &= np.lib.stride_tricks.sliding_window_view(strict, 2 * radius).all(1)
    return np.pad(ok, radius)


def pairs(x, valid, group, radius, dt, threshold, isolated):
    complete = centered(x, valid, radius)
    tail = x[:, 5] > threshold
    count = np.convolve(
        tail.astype(int), np.ones(2 * radius + 1, dtype=int), mode="same"
    )
    if not complete.any():
        return np.empty((0, 2), int)
    case = complete & tail
    control = complete & ~tail
    if isolated:
        case &= count == 1
        control &= count == 0
    out = []
    for v in np.unique(group[case]):
        c = np.flatnonzero(case & (group == v))
        ref = np.flatnonzero(control & (group == v))
        if not len(ref):
            continue
        # Keep the two windows disjoint. Evaluate the nearest control in
        # each direction using the actual step timestamps, not step count.
        prior = np.searchsorted(ref, c - 2 * radius, side="left") - 1
        after = np.searchsorted(ref, c + 2 * radius, side="right")
        idx = np.stack([prior, after], axis=1)
        pick = ref[np.clip(idx, 0, len(ref) - 1)]
        distance = np.abs(x[pick, 0] - x[c, 0, None])
        distance[(idx < 0) | (idx >= len(ref))] = np.inf
        j = distance.argmin(axis=1)
        accept = distance.min(axis=1) <= dt
        out.extend(zip(c[accept], pick[np.arange(len(c)), j][accept]))
    return np.array(out, dtype=int).reshape(-1, 2)


def comparison(x, p, radius, threshold):
    idx = p[:, :, None] + np.arange(-radius, radius + 1)
    record = x[idx]
    diff = record[:, 0] - record[:, 1]
    draft_count = (record[:, 0, :, 5] > threshold).sum(1) - (
        record[:, 1, :, 5] > threshold
    ).sum(1)
    center = diff[:, radius]
    return np.column_stack(
        [
            center[:, 1],
            center[:, 4],
            center[:, 5],
            diff[:, :radius, 1].sum(1),
            diff[:, radius + 1 :, 1].sum(1),
            diff[:, :, 1].sum(1),
            diff[:, :, 4].sum(1),
            diff[:, :, 5].sum(1),
            draft_count,
            np.abs(center[:, 0]),
        ]
    )


def report(args):
    for name in args.names:
        data = []
        for worker in range(args.workers):
            part = name + ".decode" + (str(worker + 1) if worker else "")
            x, q = (
                np.load(args.path / (part + ext), mmap_mode="r")
                for ext in [".cycle86.npy", ".queue87.npy"]
            )
            valid, group = eligible(x, q, args.start, args.stop, args.cap, args.max_age)
            print(
                name,
                worker,
                "eligible / tails",
                valid.sum(),
                (valid & (x[:, 5] > args.threshold)).sum(),
            )
            data.append((x, valid, group))
        for r in args.radii:
            for iso in (True, False):
                pairs_by_worker = [
                    pairs(x, v, g, r, args.near, args.threshold, iso)
                    for x, v, g in data
                ]
                changes = np.concatenate(
                    [
                        comparison(x, p, r, args.threshold)
                        for (x, v, g), p in zip(data, pairs_by_worker, strict=True)
                    ]
                )
                if not len(changes):
                    continue
                print(
                    name,
                    r,
                    "isolated" if iso else "all",
                    len(changes),
                    "controls",
                    sum(len(set(p[:, 1])) for p in pairs_by_worker),
                    "mean",
                    np.round(changes.mean(0), 3).tolist(),
                    "median total",
                    round(float(np.median(changes[:, 5])), 3),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--stop", type=float, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--cap", type=int, default=4)
    p.add_argument("--threshold", type=float, default=4.0)
    p.add_argument("--near", type=float, default=5.0)
    p.add_argument("--max-age", type=float, default=1.0)
    p.add_argument("--radii", nargs="+", type=int, default=[1, 4, 16])
    report(p.parse_args())
