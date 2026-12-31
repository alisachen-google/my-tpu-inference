"""Align D reservations with complete cycles and fixed client stream sets.

The private input has cycle86, queue87 and stable30 (--exclude-ambiguous)
arrays plus TP0 staging records from pp_staging. Each exposure is the
number of occupied reservations immediately before a target begins.
A reservation can include time waiting for the producer. The comparison
is descriptive and does not measure the effect of changing the budget.
"""

import argparse
import gzip
from pathlib import Path
import numpy as np
from pp_draft_neighbors import eligible
from pp_draft_submission import state_at
from pp_staging import Timeline


def spans(stable):
    """Split at missed steps and changes of context, row count or program."""
    if stable.ndim != 2 or stable.shape[1] != 10 or not np.isfinite(stable).all():
        raise ValueError("invalid stable30 array")
    if not len(stable):
        return np.array([], dtype=int)
    ts = np.rint(stable[:, 1] * 1e6).astype(np.int64)
    if np.any(np.diff(ts) <= 0):
        raise ValueError("expected one worker in time order")
    us = np.rint(stable[:, 4] * 1e3).astype(np.int64)
    change = np.any(np.diff(stable[:, [0, 2, 3, 8, 9]], axis=0) != 0, axis=1)
    return np.cumsum(np.r_[True, change | (np.diff(ts) != us[:-1])]) - 1


def compare(groups, metrics, exposed, reference):
    """Use the mean of all eligible controls within the same contiguous span."""
    if (
        np.any(exposed & reference)
        or metrics.shape[0] != len(groups)
        or not np.isfinite(metrics).all()
    ):
        raise ValueError("overlapping groups or invalid measurements")
    sums = np.zeros((len(groups), metrics.shape[1]))
    counts = np.bincount(groups[reference], minlength=len(groups))
    np.add.at(sums, groups[reference], metrics[reference])
    use = exposed & (counts[groups] > 0)
    labels = groups[use]
    delta = metrics[use] - sums[labels] / counts[labels, None]
    return len(np.unique(labels)), delta


def add(rows, key, metrics):
    if len(metrics):
        rows.setdefault(key, []).append(metrics)


def summarize(rows):
    for key, parts in rows.items():
        x = np.vstack(parts)
        print(key, len(x), *np.round(x.mean(0), 5))


def accumulate(rows, timeline, x, q, z, args, offset):
    keep, load = eligible(x, q, args.start, args.stop, args.cap, args.max_age)
    subset = x[keep]
    if not len(subset):
        raise ValueError("no eligible cycles")
    used, _, age = state_at(
        timeline, args.midnight, np.rint(subset[:, 0] * 1e6).astype(np.int64)
    )
    measures = np.c_[
        subset[:, [1, 4, 5]],
        subset[:, 1] - subset[:, 4] - subset[:, 5],
        100 * (subset[:, 5] > args.threshold),
    ]
    if offset == 0:
        for k in range(timeline.slots + 1):
            add(rows, f"held_{k}", measures[used == k])
        add(rows, "busy_held", measures[(load[keep] == 3) & (used > 0)])
        add(
            rows,
            "busy_idle20",
            measures[(load[keep] == 3) & (used == 0) & (age > 20000)],
        )
    valid = (
        (z[:, 1] >= args.start)
        & (z[:, 1] + z[:, 4] * 0.001 <= args.stop)
        & (z[:, 2] == args.cap)
    )
    z = z[valid]
    if not len(z):
        return
    groups = spans(z)
    exposure, _, age = state_at(
        timeline, args.midnight, np.rint((z[:, 1] + offset) * 1e6).astype(np.int64)
    )
    ref = (exposure == 0) & (age > 20000)
    measures = np.c_[z[:, 4:8], 100 * (z[:, 6] > args.threshold)]
    for k in range(1, timeline.slots + 1):
        n, delta = compare(groups, measures, exposure == k, ref)
        if n:
            add(rows, f"matched_delta_{k}_shift_{offset}", delta)


def load_timeline(cycles, logs, stub):
    if logs:
        with gzip.open(logs / (stub + ".gz"), "rt", errors="replace") as f:
            return Timeline.read(f)
    states = np.load(cycles / (stub + ".stage.npy"))
    slots = int((cycles / (stub + ".slots")).read_text())
    return Timeline(slots, states.tolist())


def report(args):
    for name in args.names:
        rows = {}
        stable = np.load(args.cycles / (name + ".stable.npy"))
        for r in range(args.workers):
            stub = name + ".decode" + (str(r + 1) if r else "")
            t = load_timeline(args.cycles, args.logs, stub)
            m = t.summary(
                *[
                    int(round((args.midnight + v) * 1e6))
                    for v in (args.start, args.stop)
                ]
            )
            print(
                stub,
                "slots,admitted,slot_s,full_s,waiting_s,waiting_full_s",
                *[
                    round(m[k], 4)
                    for k in (
                        "slots",
                        "admitted",
                        "slot_seconds",
                        "full_s",
                        "waiting_s",
                        "waiting_full_s",
                    )
                ],
            )
            x, q = [
                np.load(args.cycles / (stub + suffix))
                for suffix in (".cycle86.npy", ".queue87.npy")
            ]
            z = stable[stable[:, 0] == r]
            for offset in args.offsets:
                accumulate(rows, t, x, q, z, args, offset)
        print(name, "steps wall_ms target_ms draft_ms transition_ms slow_pct")
        summarize(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cycles", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--stop", type=float, required=True)
    p.add_argument("--midnight", type=int, required=True)
    p.add_argument("--logs", type=Path)
    p.add_argument("--offsets", type=float, nargs="+", default=[0, -1, 1])
    p.add_argument("--cap", type=int, default=4)
    p.add_argument("--max-age", type=float, default=1)
    p.add_argument("--threshold", type=float, default=4)
    p.add_argument("--workers", type=int, default=2)
    report(p.parse_args())
