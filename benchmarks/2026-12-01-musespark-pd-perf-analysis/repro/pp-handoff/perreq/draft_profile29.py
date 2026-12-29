"""Summarize the current BF16 draft step under matched scheduler state.

Use the rank and PJRT arrays described in pjrt_submission29.py in the
same private directory. Each included call belongs to a complete second
with at least two stable batch observations. Use no clock extrapolation.
"""

import numpy as np

from pjrt_submission29 import EXAMPLE


def subset(stub):
    a = np.load(stub + ".rank29.npy", mmap_mode="r")
    s = np.load(stub + ".submit29.npy")
    rows = {int(r[0]): int(r[1]) for r in s if r[3] >= 2 and 49103 <= r[0] < 52322}
    t = a[:, 0, 2] // 1_000_000
    lookup = np.zeros(86400, dtype=np.int32)
    for sec, num in rows.items():
        lookup[sec] = num
    selected = np.flatnonzero(
        (lookup[t] > 0) & (a[:, :, 2].min(1) > 0) & (a[:, 0, 0] // 1_000_000 == t)
    )
    starts = a[selected, :, 0]
    ends = a[selected, :, 1]
    width = (ends - starts).mean(1)
    core = np.maximum(0, ends.min(1) - starts.max(1))
    return np.column_stack(
        (lookup[t[selected]], width, core, ends.max(1) - starts.max(1))
    )


def summary(stubs):
    data = np.vstack([subset(n) for n in stubs])
    for lo, hi in [(1, 3), (4, 6), (7, 10), (11, 14)]:
        x = data[(data[:, 0] >= lo) & (data[:, 0] <= hi)]
        if not len(x):
            continue
        w = x[:, 1]
        print(
            stubs[0],
            lo,
            hi,
            len(x),
            *[
                round(float(q), 2)
                for q in [
                    w.mean(),
                    *np.percentile(w, [10, 50, 90, 99]),
                    np.median(x[:, 2]),
                    np.median(x[:, 3]),
                    100 * np.mean(w > 2e3),
                    100 * w[w > 2e3].sum() / w.sum(),
                ]
            ],
        )


if __name__ == "__main__":
    print(
        "stub low high calls mean p10 p50 p90 p99 common50 after_last50 percent_gt2 percent_time_gt2"
    )
    summary(EXAMPLE[1:3])
    summary(EXAMPLE[3:])
