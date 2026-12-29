"""Separate average per-rank time around the eight-rank intersection.

Use the full timed windows of chip_time29, including drain. Only applicable
when each rank has identical ordered launch counts for that program on a
worker. Within a type, a single launch of lag would invalidate this analysis.
The categories are geometry of recorded intervals, not hardware counters.
"""

from collections import defaultdict

import numpy as np

from chip_time29 import AGG, PP, capture, client, window


def analyze(name, intervals, tracks):
    start, end = np.array(window(name)) * 1e6
    count = sum(x.output for x in client(name))
    for kind in ["draft", "target"]:
        by_proc = defaultdict(list)
        for key, seq in intervals.items():
            if tracks[key][0] == "P":
                continue
            a = np.asarray(
                [
                    (max(x, start), min(y, end))
                    for x, y, op in seq
                    if op == kind and y > start and x < end
                ],
                dtype=np.float64,
            )
            by_proc[key[0]].append(a)
        batches = []
        for pid, rows in sorted(by_proc.items()):
            print(name, kind, pid, [len(x) for x in rows], flush=True)
            assert len(rows) == 8
            c = np.stack(rows, axis=1)
            x, y = c[:, :, 0], c[:, :, 1]
            assert (x[1:] >= y[:-1]).all() and (y >= x).all()
            last = x.max(1)
            first = y.min(1)
            duration = (y - x).mean(1)
            before = (np.minimum(last[:, None], y) - x).mean(1)
            common = np.maximum(0, first - last)
            post = duration - before - common
            assert post.min() >= -1e-4 and before.min() >= 0 and duration.min() >= 0
            print(
                "medians, no intersection, previous still active on any rank",
                np.median(np.ptp(x, 1)),
                np.median(np.ptp(y, 1)),
                (common == 0).sum(),
                (x[1:].min(1) < y[:-1].max(1)).sum(),
                flush=True,
            )
            batches.append(
                np.stack(
                    [duration, before, common, post, np.ptp(x, 1), np.ptp(y, 1), last],
                    axis=1,
                )
            )
        c = np.vstack(batches)
        print(
            "average time us, mean duration, before all arrive, common interval, after, range of starts and ends",
            np.round(c.mean(0)[:6], 3),
        )
        print("chip us / output", np.round(c.sum(0)[:4] * 4 / count, 4))
        print(
            "p10 p50 p90 p99",
            np.round(np.percentile(c[:, :4], [10, 50, 90, 99], axis=0), 2),
        )
        for i in [2, 5, 10, 20] if kind == "draft" else [10, 15, 20, 50]:
            mask = c[:, 0] > i * 1e3
            print(
                "mean rank duration over ms, count and chip us / output",
                i,
                mask.sum(),
                np.round(c[mask, :4].sum(0) * 4 / count, 4),
            )


if __name__ == "__main__":
    for job in (AGG, PP[-1]):
        capture(job, analyze)
