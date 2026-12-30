"""Within-worker estimate of the context cost of a decode step.

Use disjoint stable intervals in the same program at fixed live count.
Choose pairs by time and prompt length only. This is a descriptive estimate.
The content, distribution across users and amount of generated KV can differ.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from paired_rows30 import intervals


def candidates(source, count, span, shift, half_width):
    # Retain actual program ids separately. Do not join intervals across
    # program changes even when two active shapes have the same row count.
    rows = source[source[:, 2] == count]
    if len(rows) == 0:
        return
    splits = np.any(np.diff(rows[:, 8:10], axis=0) != 0, axis=1)
    grouped = defaultdict(list)
    for part in np.split(rows, np.flatnonzero(splits) + 1):
        for item in intervals(part):
            group = (int(item[0]), int(part[0, 8]), int(part[0, 9]))
            grouped[group].append(item)
    for (worker, _, _), batch in grouped.items():
        # The half-open time window is relative to the earlier observation.
        batch = np.array(sorted(batch, key=lambda x: x[1]))
        edges = []
        for i, base in enumerate(batch):
            stop = np.searchsorted(batch[:, 1], base[1] + span, "right")
            for j in range(i + 1, stop):
                error = abs(abs(base[3] - batch[j, 3]) - shift)
                if error <= half_width:
                    edges.append((error, batch[j, 1] - base[1], i, j))
        seen = set()
        for _, _, i, j in sorted(edges):
            if i in seen or j in seen:
                continue
            seen.update([i, j])
            left, right = sorted((batch[i], batch[j]), key=lambda x: x[3])
            assert left[0] == right[0] == worker and left[2] == right[2] == count
            assert right[3] > left[3]
            yield left, right


def report(data, count, span, shift, tolerance):
    paired = list(candidates(data, count, span, shift, tolerance))
    if not paired:
        return
    a, b = np.array(paired).transpose(1, 0, 2)
    for worker in [*np.unique(a[:, 0]), None]:
        keep = a[:, 0] == worker if worker is not None else np.ones(len(a), bool)
        x, y = a[keep], b[keep]
        d = y - x
        print(
            "worker",
            "*" if worker is None else int(worker),
            "n",
            len(d),
            "gap_s",
            round(np.median(abs(d[:, 1])), 2),
            "prompts",
            *np.median(np.c_[x[:, 3], y[:, 3], d[:, 3]], axis=0).round().astype(int),
            "target_ms",
            *np.median(np.c_[x[:, 5], y[:, 5]], axis=0).round(3),
            "delta_ms",
            *np.median(d[:, 4:8], axis=0).round(3),
            "target_ms_per_100k",
            round(np.median(d[:, 5] * 100000 / d[:, 3]), 4),
            "positive",
            round((d[:, 5] > 0).mean(), 4),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("count", type=int)
    ap.add_argument("--span", type=int, default=180)
    ap.add_argument("--shift", type=int, default=262144)
    ap.add_argument("--tolerance", type=int, default=16384)
    cfg = ap.parse_args()
    assert cfg.count > 0 and cfg.span > 0 and 0 <= cfg.tolerance < cfg.shift
    report(np.load(cfg.input), cfg.count, cfg.span, cfg.shift, cfg.tolerance)
