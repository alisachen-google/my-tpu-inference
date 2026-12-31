"""Compare full decode cycles within a simultaneous window at two transfer loads.

Use the cycle86 and queue87 private extracts. A TP0 queue snapshot is the
most recent log entry strictly before the target start (within max_age).
It counts rooms, not necessarily active DMAs. Durations include waiting on
other ranks. The clock of container logs can lag device execution.
"""

import argparse
from pathlib import Path

import numpy as np


def select(x, q, start, stop, cap, age, limit):
    if not (
        len(q)
        and q.shape[1] == 4
        and x.shape[1] == 6
        and np.all(np.isfinite(q))
        and np.all(np.isfinite(x))
        and np.all(np.diff(q[:, 0]) >= 0)
        and np.all(np.diff(x[:, 0]) > 0)
    ):
        raise ValueError("Invalid queue or cycle records")
    valid = (
        (x[:, 0] >= start)
        & (x[:, 0] + x[:, 1] * 0.001 <= stop)
        & (x[:, 2] == cap)
        & (x[:, 3] == cap)
        & (x[:, 1] < limit)
    )
    ix = np.searchsorted(q[:, 0], x[:, 0], "left") - 1
    accept = valid & (ix >= 0) & (x[:, 0] - q[ix, 0] <= age)
    return np.column_stack([x[accept], q[ix[accept], 2]]), int(valid.sum())


def summarize(rows, tail):
    if not len(rows):
        return []
    draft = rows[:, 5]
    result = [
        len(rows),
        rows[:, 1].mean(),
        rows[:, 4].mean(),
        draft.mean(),
        np.quantile(draft, 0.50),
        np.quantile(draft, 0.99),
        100 * np.mean(draft > tail),
        1000 * np.maximum(draft - tail, 0).mean(),
    ]
    return [result[0], *np.round(result[1:], 5).tolist()]


def main(args):
    print(
        "cycles, wall/target/draft/median draft/p99 draft ms, draft above threshold %, excess us/cycle"
    )
    for n in args.names:
        pool = []
        for r in range(args.decoders):
            stem = n + ".decode" + (str(r + 1) if r else "")
            x = np.load(args.cache / (stem + ".cycle86.npy"), mmap_mode="r")
            q = np.load(args.cache / (stem + ".queue87.npy"))
            vals, count = select(
                x, q, args.start, args.stop, args.cap, args.max_age, args.max_ms
            )
            print(stem, len(vals), "of", count, "full", summarize(vals, args.tail))
            pool.append(vals)
        all_rows = np.concatenate(pool)
        print(n, "pooled", summarize(all_rows, args.tail))
        edges = [0, 1, args.cap, 2 * args.cap, np.inf]
        for lower, upper in zip(edges, edges[1:]):
            subset = all_rows[(all_rows[:, -1] >= lower) & (all_rows[:, -1] < upper)]
            print(n, lower, upper, summarize(subset, args.tail))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--stop", type=float, required=True)
    parser.add_argument("--cap", type=int, required=True)
    parser.add_argument("--max-ms", type=float, default=100)
    parser.add_argument("--max-age", type=float, default=1)
    parser.add_argument("--tail", type=float, default=4)
    parser.add_argument("--decoders", type=int, default=2)
    args = parser.parse_args()
    if (
        not 0 <= args.start < args.stop <= 86400
        or min(args.cap, args.decoders, args.max_ms, args.max_age, args.tail) <= 0
    ):
        parser.error("Supply a nonempty same-day window and positive parameters")
    main(args)
