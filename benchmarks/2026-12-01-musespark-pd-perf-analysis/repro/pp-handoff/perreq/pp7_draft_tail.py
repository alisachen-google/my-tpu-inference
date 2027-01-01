"""Match final target and draft on the last pipeline stage; bound empty slots.
The next nonempty forward can be later than the actual output handoff.
"""

import csv
import sys
from pathlib import Path
import numpy as np
from pp_result_wait import weights
from pp_prefill_demand import cover


def read(path, z, steps):
    import re

    x, a = z["x"], z["ages"]
    day = int(x[0, 1] // 86400) * 86400
    bb, dd = [], []
    for line in path.read_text().splitlines():
        h, t, s, k = line.rstrip().split()
        if not k.startswith(("muse_spark_", "dflash_")):
            continue
        split = int(re.search(r"_split(\d+)_", k)[1])
        (dd if k.startswith("dflash_") else bb).append(
            [float(h), float(t), float(s), split]
        )
    b = np.array(sorted(bb, key=lambda v: v[1]))
    d = np.array(sorted(dd, key=lambda v: v[1]))
    ok = a[:, 0] >= 0
    row = int(np.flatnonzero(ok)[0])
    (first,) = np.flatnonzero(abs(b[:, 2] + day - a[row, 5]) < 2e-6) - int(a[row, 1])
    b = b[first : first + len(steps)]
    j = np.searchsorted(d[:, 1], b[:, 2] - 1e-7)
    assert first >= 0
    assert j.max() < len(d)
    assert np.all(np.diff(j) == 1)
    d = d[j]
    assert np.all(np.diff(b[:, 0]) >= 0) and np.all(b[:, 3] + 8 == d[:, 3])
    assert np.all(b[1:, 1] >= d[:-1, 2]) and np.all(d[:, 1] >= b[:, 2] - 1e-6)
    assert len(b) == len(steps)
    t = b[:, 2] + day
    assert np.max(abs((b[:, 2] - b[:, 1]) * 1000 - steps[:, 17])) < 0.006
    assert np.max(abs(t[a[ok, 1].astype(int)] - a[ok, 5])) < 2e-6
    return b, d, day


def measure(n, root, z, steps, age, trim=60):
    x, a = z["x"], z["ages"]
    g = [z["q0"], z["q1"]]
    (cap,) = {int(v[:, 1].max()) for v in g}
    b, d, day = read(root / (n + ".module"), z, steps)
    first, final = a[:, 2], a[:, 5]
    cp, ft = x[:, 4], x[:, 5]
    assert np.all(cp <= ft)
    known = (a[:, 0] >= 0) & (x[:, 3] <= first) & (first <= final) & (final <= ft)
    last = a[:, 1].astype(int)
    end = np.maximum(cp, final)
    draft = np.minimum(end, np.maximum(final, d[last, 2] + day))
    next_fwd = np.r_[b[1:, 0] + day, np.inf][last]
    handoff = np.minimum(end, np.maximum(draft, next_fwd))
    left = np.stack([final, draft, handoff, end])
    right = np.stack([draft, handoff, end, ft])
    assert np.all(right[:, known] >= left[:, known])
    lo, hi = x[:, 1].min() + trim, ft.max() - trim
    times = np.unique(
        np.concatenate(
            (
                [lo, hi],
                left.ravel(),
                ft,
                *(v[:, 0] + off for v in g for off in (-age, 0.0, age)),
            )
        )
    )
    times = times[(times >= lo) & (times <= hi)]
    dt = np.diff(times)
    t = times[:-1] + dt * 0.5
    valid, under, both, pair = weights(g, t, age, cap)
    for rank in (0, 1):
        mask = known & (x[:, 0] == rank)

        def count(start, r, m=mask):
            return cover(start[m], r[m], t)

        each = np.array([count(start, r) for start, r in zip(left, right)])
        bulk = count(final, ft)
        assert np.array_equal(each.sum(axis=0), bulk)
        one = mask & (a[:, 0] == a[:, 1])
        small = mask & (x[:, 11] <= 4096)
        before = mask & (next_fwd <= final)
        extra = dict(
            wait_after_50ms=count(np.minimum(draft + 0.05, handoff), handoff),
            wait_after_250ms=count(np.minimum(draft + 0.25, handoff), handoff),
            wait_single=count(draft, handoff, one),
            wait_small=count(draft, handoff, small),
            tail_after_250ms=count(np.minimum(handoff + 0.25, end), end),
            tail_before=count(handoff, end, before),
            tail_single=count(handoff, end, one),
            tail_small=count(handoff, end, small),
        )
        for scheme, ok, demand in (
            ("carry", valid, under[rank]),
            ("bracket", both, pair[rank]),
        ):
            h = demand * ok

            def mass(y):
                return float(np.dot(dt, y))

            def assign(y):
                return mass(np.minimum(y, h))

            total = assign(bulk)
            res = dict(
                run=n,
                age=age,
                mode=scheme,
                rank=rank,
                cap=cap,
                n=int(mask.sum()),
                next_precedes=int(before.sum()),
                capacity=mass(ok * cap),
                empty=mass(h),
                post_forward=total,
            )
            for k, y in zip(("draft", "until_next", "tail", "after_check"), each):
                res[k + "_min"] = total - assign(bulk - y)
                res[k + "_max"] = assign(y)
            for k, y in extra.items():
                res[k + "_max"] = assign(y)
            yield {
                k: round(v, 6) if isinstance(v, float) else v for k, v in res.items()
            }


if __name__ == "__main__":
    root, base, steps = map(Path, sys.argv[1:4])
    w = None
    for n in sys.argv[4:]:
        z = dict(np.load(base / (n + ".ext.npz")))
        table = np.load(steps / (n + ".rows.npz"))["x"]
        for age in (0.25, 0.5, 1.0):
            for row in measure(n, root, z, table, age):
                if w is None:
                    w = csv.DictWriter(
                        sys.stdout, fieldnames=list(row), lineterminator="\n"
                    )
                    w.writeheader()
                w.writerow(row)
