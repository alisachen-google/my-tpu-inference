"""Estimate incremental verification work at one-stream transitions.

Use stable30 --timed-routes output for one run. There must be exactly one
client stream boundary between the two adjacent, run-length checked windows
on the same worker. No cycles are reused. A join and a departure have
opposite time order, but deltas always mean more rows minus fewer rows.
The client prompt count omits generated KV and the comparison does not
identify the causal effect of a cap change or predict a throughput curve.
"""

import argparse
from pathlib import Path
import json

import numpy as np


def changes(rows, times, states, size, window):
    """Collect non-overlapping adjacent pairs on one worker."""
    if size < 1 or window <= 0 or not np.isfinite(window):
        raise ValueError("positive neighboring cycle count and time limit required")
    if (
        rows.ndim != 2
        or rows.shape[1] != 10
        or times.ndim != 1
        or states.shape != (len(times), 2)
        or not all(np.isfinite(v).all() for v in (rows, times, states))
        or np.any(np.diff(times) < 0)
        or np.any(states < 0)
    ):
        raise ValueError("invalid clocks")
    if not len(rows):
        return []
    if (
        np.any(rows[:, 0] != rows[0, 0])
        or np.any(rows[:, 2] != np.floor(rows[:, 2]))
        or np.any(rows[:, 2] < 1)
        or np.any(rows[:, 4:7] <= 0)
        or np.any(rows[:, 7] < -1e-6)
        or not np.allclose(rows[:, 4], rows[:, 5:8].sum(axis=1), atol=1e-5, rtol=0)
    ):
        raise ValueError("inconsistent worker or cycle")
    start = np.rint(rows[:, 1] * 1e6).astype(np.int64)
    end = start + np.rint(rows[:, 4] * 1e3).astype(np.int64)
    if np.any(start[1:] < end[:-1]) or np.any(end <= start):
        raise ValueError("overlapping or empty steps")
    state = np.searchsorted(times, start, side="right") - 1
    if (
        np.any(state < 0)
        or np.any(np.searchsorted(times, end, side="right") - 1 != state)
        or not np.array_equal(rows[:, 2:4], states[state])
    ):
        raise ValueError("live set does not match measured cycles")
    cut = (
        (end[:-1] != start[1:])
        | (np.diff(state) != 0)
        | np.any(np.diff(rows[:, 8:], axis=0) != 0, axis=1)
    )
    boundaries = np.r_[0, 1 + np.flatnonzero(cut), len(rows)]
    result = []
    last_end = 0
    for left, i, right in zip(
        boundaries[:-2], boundaries[1:-1], boundaries[2:], strict=True
    ):
        if i - left < size or right - i < size or i - size < last_end:
            continue
        gap = (start[i] - end[i - 1]) / 1e6
        if state[i] - state[i - 1] != 1 or gap > window:
            continue
        delta = int(rows[i, 2] - rows[i - 1, 2])
        if abs(delta) != 1:
            continue
        before, after = rows[i - size : i], rows[i : i + size]
        small, big = (before, after) if delta == 1 else (after, before)
        tokens = big[0, 3] - small[0, 3]
        if tokens <= 0:
            raise ValueError("invalid extra prompt")
        low_rows, h = int(small[0, 2]), int(big[0, 2])
        a = np.median(small[:, 4:8], axis=0)
        b = np.median(big[:, 4:8], axis=0)
        result.append(
            (
                h,
                delta,
                tokens,
                gap,
                *a,
                *b,
                100 * (h * a[0] / (low_rows * b[0]) - 1),
                100 * (a[0] / b[0] - 1),
            )
        )
        last_end = i + size
    return result


def report(pairs):
    p = np.array(pairs).reshape(-1, 14)
    out = []
    for h in sorted(set(p[:, 0].astype(int))):
        for direction in (0, 1, -1):
            group = p[(p[:, 0] == h) & ((direction == 0) | (p[:, 1] == direction))]
            for name, a in [
                ("all", group),
                ("short", group[group[:, 2] < 131072]),
                ("long", group[group[:, 2] >= 131072]),
            ]:
                if not len(a):
                    continue
                q = np.median(a, axis=0)
                out.append(
                    dict(
                        rows=int(h),
                        direction=direction,
                        cohort=name,
                        pairs=len(a),
                        extra_input=float(q[2]),
                        median_gap_s=round(float(q[3]), 4),
                        low_ms=round(float(q[4]), 4),
                        high_ms=round(float(q[8]), 4),
                        delta_ms=np.median(a[:, 8:12] - a[:, 4:8], axis=0)
                        .round(4)
                        .tolist(),
                        step_work_gain_pct=round(float(q[12]), 3),
                        per_user_pct=round(float(q[13]), 3),
                    )
                )
    return out


def main():
    from stable30 import boundaries, routed

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("routes", type=Path)
    p.add_argument("stable", type=Path)
    p.add_argument("name")
    p.add_argument("--size", type=int, nargs="+", default=[8])
    p.add_argument("--window", type=float, nargs="+", default=[0.5])
    a = p.parse_args()
    groups, midnight = routed(a.name, a.routes, timed_routes=True)
    data = np.load(a.stable / (a.name + ".stable.npy"), allow_pickle=False)
    if set(groups) != set(data[:, 0]):
        raise ValueError("worker set changed")
    for count in a.size:
        for wait in a.window:
            pairs = []
            for rank, turns in sorted(groups.items()):
                ts, st = boundaries(turns, midnight)
                pairs.extend(changes(data[data[:, 0] == rank], ts, st, count, wait))
            print(
                json.dumps(
                    dict(name=a.name, size=count, window=wait, report=report(pairs)),
                    allow_nan=False,
                )
            )


if __name__ == "__main__":
    main()
