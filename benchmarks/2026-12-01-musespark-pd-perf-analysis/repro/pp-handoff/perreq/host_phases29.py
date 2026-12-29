"""Break two gaps between consecutive targets into ordered timestamp ranges.

All durations are wall time on the *latest* of eight ranks at each
boundary. The host and execution overlaps are intentional. This is an
ordering of observed events, not a model of how much a speedup buys.
"""

import numpy as np

EXTRA = [
    "before_d",
    "d_before_scheduling",
    "d_scheduling",
    "d_submitted",
    "before_t",
    "t_before_scheduling",
    "t_scheduling",
    "t_submitted",
    "d_first",
    "d_skew",
    "d_span",
    "t_first",
    "t_skew",
    "t_span",
    "d_sched_late",
    "t_sched_late",
    "d_after_finish",
    "t_after_finish",
    "d_cpu_tail",
    "d_finish_spread",
    "t_finish_spread",
]


def phases(tr, sd, fd, st, ft, i):
    j = i + 1
    ref = tr[i, :, 2].max(1)

    def ranges(left, right, start, finish):
        start = start[j]
        finish = finish[j]
        first = start.min(1)
        last = start.max(1)
        sent = finish.max(1)
        assert np.all(start <= finish) and np.all(left <= right)
        a = np.clip(last, left, right)
        b = np.clip(sent, left, right)
        return [
            right - left,
            a - left,
            b - a,
            right - b,
            first - ref,
            last - first,
            sent - last,
            1000 * (last > left),
            1000 * (right > sent),
        ]

    d = ranges(tr[i, :, 3].max(1), tr[j, :, 0].max(1), sd, fd)
    t = ranges(tr[j, :, 1].max(1), tr[j, :, 2].max(1), st, ft)
    r = (
        np.column_stack(
            [
                *d[:4],
                *t[:4],
                *d[4:7],
                *t[4:7],
                d[7],
                t[7],
                d[8],
                t[8],
                sd[j].max(1) - ft[i].max(1),
                np.ptp(fd[j], axis=1),
                np.ptp(ft[j], axis=1),
            ]
        )
        / 1000
    )
    assert r.shape[1] == len(EXTRA)
    for k in [0, 4]:
        assert np.allclose(r[:, k], r[:, k + 1 : k + 4].sum(1))
    return r
