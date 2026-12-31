"""Match stable decode intervals by live prompt sizes and time.

Input is stable30 --timed-routes --exclude-ambiguous. Drop intervals with
fewer than five cycles by default. Compare the means within disjoint pairs
and give each pair one vote, independent of duration. This controls the
prompt sizes, not the generated lengths, placement or incoming KV load.
Also compare the median cycle and the excess over a fixed draft threshold.
The latter is a diagnostic, not a prediction of recoverable wall time.
"""

import argparse
from pathlib import Path
import numpy as np

from matched_runs30 import distributions
from pp_staging_cycles import spans
from stable30 import routed


def aggregate(rows, minimum, threshold):
    """Input is one worker, already filtered to one concurrency."""
    if minimum < 1 or threshold <= 0:
        raise ValueError("invalid interval or threshold")
    s = spans(rows)
    if not len(s):
        return np.empty((0, 13))
    out = []
    cuts = np.r_[0, np.flatnonzero(np.diff(s)) + 1, len(s)]
    for i, j in zip(cuts[:-1], cuts[1:], strict=True):
        if j - i < minimum:
            continue
        a = rows[i:j]
        draft = a[:, 6]
        out.append(
            [
                *np.median(a[:, :4], axis=0),
                *a[:, 4:8].mean(0),
                np.median(a[:, 4]),
                np.median(draft),
                np.mean(draft > threshold) * 100,
                np.maximum(0, draft - threshold).mean(),
                len(a),
            ]
        )
    return np.array(out, dtype=float).reshape(-1, 13)


def match(sets, vectors, seconds, distance, worker=False):
    """Use the same time and length objective as matched_runs30.match."""
    a, b = sets
    v, w = vectors
    edges = []
    order = np.argsort(b[:, 1])
    times = b[order, 1]
    for i, item in enumerate(a):
        lo = times.searchsorted(item[1] - seconds, "left")
        hi = times.searchsorted(item[1] + seconds, "right")
        subset = order[lo:hi]
        valid = (b[subset, 2] == item[2]) & (np.abs(b[subset, 3] - item[3]) <= distance)
        if worker:
            valid &= b[subset, 0] == item[0]
        for j in subset[valid]:
            diffs = [abs(x - y) for x, y in zip(v[i], w[j], strict=True)]
            if max(diffs) > distance:
                continue
            edges.append(
                (sum(diffs), abs(item[3] - b[j, 3]), abs(item[1] - b[j, 1]), i, int(j))
            )
    seen_a, seen_b = set(), set()
    for _, _, _, i, j in sorted(edges):
        if i in seen_a or j in seen_b:
            continue
        seen_a.add(i)
        seen_b.add(j)
        yield i, j


def prepare(args, name):
    workers, midnight = routed(name, args.events, [], timed_routes=True)
    x = np.load(args.folder / (name + ".stable.npy"))
    mask = (
        (x[:, 2] == args.rows)
        & (x[:, 1] >= args.start)
        & (x[:, 1] + x[:, 4] * 0.001 <= args.stop)
    )
    episodes = np.vstack(
        [
            aggregate(x[mask & (x[:, 0] == k)], args.minimum, args.threshold)
            for k in sorted(workers)
        ]
    )
    if not len(episodes):
        raise ValueError("no stable intervals")
    return episodes, distributions(episodes, workers, midnight)


def report(args):
    sets, vectors = zip(*(prepare(args, n) for n in args.names), strict=True)
    for worker in [False, True]:
        for seconds, distance in [(180, 32768), (90, 16384)]:
            pairs = list(match(sets, vectors, seconds, distance, worker))
            if not pairs:
                continue
            i, j = zip(*pairs, strict=True)
            a, b = sets[0][list(i)], sets[1][list(j)]
            print("worker seconds distance pairs", worker, seconds, distance, len(a))
            print(
                "cycles time_delta prompt_delta",
                int(a[:, 12].sum()),
                int(b[:, 12].sum()),
                *np.round(np.median(np.abs(a[:, [1, 3]] - b[:, [1, 3]]), axis=0), 3),
            )
            print(
                "mean cycle target draft transition median_cycle median_draft slow_pct excess_ms"
            )
            for label, data in zip(
                [*args.names, "difference"], [a, b, a - b], strict=True
            ):
                print(label, *np.round(data[:, 4:12].mean(0), 6))
            print(
                "median paired difference",
                *np.round(np.median(a[:, 4:12] - b[:, 4:12], axis=0), 6),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("events", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("names", nargs=2)
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--stop", type=float, required=True)
    p.add_argument("--rows", type=int, required=True)
    p.add_argument("--minimum", type=int, default=5)
    p.add_argument("--threshold", type=float, default=4.0)
    args = p.parse_args()
    if not 0 <= args.start < args.stop <= 86400 or args.rows <= 0:
        p.error("need same-day UTC seconds and a positive row count")
    report(args)
