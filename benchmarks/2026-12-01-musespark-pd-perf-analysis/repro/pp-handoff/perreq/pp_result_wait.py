"""Split last-stage to first-token exposure at the first PP0 checkpoint.

Queue size is sampled. Two choices: carry the preceding sample for at most
age, or require both bounding samples to agree there are unfilled rows.
Overlapping requests compete for vacancies. Show both assignment orders.
"""

import sys
import csv
from pathlib import Path
import numpy as np
from pp_prefill_demand import queue, cover


def weights(g, t, age, cap):
    q = [queue(v, t, age) for v in g]
    valid = q[0][0] & q[1][0]
    under = []
    after = []
    for d in (0, 1):
        r, p, tr, ready = q[d][1]
        under.append((cap - r) * (tr > 0) * (ready == 0))
        v = g[d]
        j = np.searchsorted(v[:, 0], t, side="left")
        take = j < len(v)
        j = j.clip(max=len(v) - 1)
        valid_next = take & (v[j, 0] - t <= age)
        r2, _, tr2, ready2 = v[j, 1:5].T
        after.append((valid_next, (cap - r2) * (tr2 > 0) * (ready2 == 0)))
    return (
        valid,
        under,
        valid & after[0][0] & after[1][0],
        [np.minimum(u, y) for u, (_, y) in zip(under, after)],
    )


def exposure(n, z, age, trim=60):
    x, a = z["x"], z["ages"]
    g = [z["q0"], z["q1"]]
    (cap,) = {int(v[:, 1].max()) for v in g}
    first, final = a[:, 2], a[:, 5]
    cp = x[:, 4]
    ft = x[:, 5]
    assert np.all(cp <= ft)
    known = (a[:, 0] >= 0) & (x[:, 3] <= first) & (first <= final) & (final <= ft)
    lo, hi = x[:, 1].min() + trim, ft.max() - trim
    span = np.unique(
        np.concatenate(
            (
                [lo, hi],
                x[:, 1:6].ravel(),
                first,
                final,
                *(v[:, 0] + off for v in g for off in (-age, 0.0, age)),
            )
        )
    )
    dt = np.diff(span[(span >= lo) & (span <= hi)])
    t = span[(span >= lo) & (span < hi)] + dt / 2
    valid, under, both, pair = weights(g, t, age, cap)
    boundary = np.maximum(cp, final)
    for d in (0, 1):
        m = known & (x[:, 0] == d)

        def count(left, right, pick=m):
            return cover(left[pick], right[pick], t)

        allpost = count(final, ft)
        pre = count(final, boundary)
        post = count(boundary, ft)
        assert np.array_equal(pre + post, allpost)
        short = m & (x[:, 7] - x[:, 9] - x[:, 10] < 4096)
        single = m & (a[:, 0] == a[:, 1])
        by_type = dict(
            pre_single=count(final, boundary, single),
            pre_short=count(final, boundary, short),
            post_single=count(boundary, ft, single),
            post_short=count(boundary, ft, short),
            post_large=count(boundary, ft, m & (x[:, 11] >= 65536)),
            post_small=count(boundary, ft, m & (x[:, 11] <= 4096)),
            post_early_cp=count(boundary, ft, m & (cp < final)),
            pre_late=count(np.minimum(boundary, final + 0.25), boundary),
            post_late=count(np.minimum(ft, boundary + 0.25), ft),
        )
        for scheme, ok, demand in (
            ("carry", valid, under[d]),
            ("bracket", both, pair[d]),
        ):
            h = demand * ok

            def mass(y):
                return round(float(dt @ y), 6)

            # Multiple arrivals may compete. Give one group first claim,
            # repeat with reversed order, and record the range.
            def assign(v):
                return mass(np.minimum(v, h))

            total = assign(allpost)
            result = dict(
                run=n,
                age=age,
                mode=scheme,
                rank=d,
                cap=cap,
                n=int(m.sum()),
                cp_before=int((m & (cp < final)).sum()),
                capacity=mass(ok * cap),
                empty=mass(h),
                post_forward=total,
                pre_min=round(total - assign(post), 6),
                pre_max=assign(pre),
                post_min=round(total - assign(pre), 6),
                post_max=assign(post),
            )
            for k, v in by_type.items():
                result[k + "_max"] = assign(v)
            yield result


def timeline(n, z, steps):
    x, a = z["x"], z["ages"]
    day = int(x[0, 1] // 86400) * 86400
    t = steps[:, 0] + day
    assert np.all(np.diff(t) >= 0)
    m = (
        (a[:, 0] >= 0)
        & (x[:, 3] <= a[:, 2])
        & (a[:, 2] <= a[:, 5])
        & (a[:, 5] <= x[:, 5])
    )
    final = a[:, 5]
    cp = x[:, 4]
    ft = x[:, 5]
    last = a[:, 1].astype(int)
    assert np.allclose(t[a[m, 0].astype(int)], a[m, 2], atol=1.0e-5, rtol=0.0)
    live = m & (cp >= final)
    count = np.searchsorted(t, cp, side="right") - 1 - last
    depth = np.searchsorted(t, final, side="right") - 1 - last
    margin = cp - final
    for name, sel in (
        ("normal", live),
        ("single", live & (a[:, 0] == a[:, 1])),
        ("many", live & (a[:, 0] != a[:, 1])),
        ("deep", live & (depth >= 10)),
        ("shallow", live & (depth < 8)),
        ("more", live & (x[:, 11] >= 65536)),
        ("small", live & (x[:, 11] <= 4096)),
        ("late", live & (margin >= 1)),
        ("early", m & (cp < final)),
    ):
        if not np.any(sel):
            continue
        for label, metric in (
            ("last_to_check", margin),
            ("check_to_token", ft - cp),
            ("last_to_token", ft - final),
            ("step_at_final", depth),
            ("step_at_check", count),
            ("new_steps", count - depth),
        ):
            values = metric[sel]
            yield dict(
                run=n,
                part=name,
                metric=label,
                n=len(values),
                p10=round(float(np.quantile(values, 0.1)), 5),
                p50=round(float(np.median(values)), 5),
                p90=round(float(np.quantile(values, 0.9)), 5),
                p99=round(float(np.quantile(values, 0.99)), 5),
                mean=round(float(np.mean(values)), 5),
                max=round(float(np.max(values)), 5),
            )


if __name__ == "__main__":
    base, steps = map(Path, sys.argv[1:3])
    which = sys.argv[3]
    assert which in ("timing", "slots")
    w = None
    for n in sys.argv[4:]:
        z = dict(np.load(base / (n + ".ext.npz")))
        it = (
            timeline(n, z, np.load(steps / (n + ".rows.npz"))["x"])
            if which == "timing"
            else (r for age in (0.25, 0.5, 1.0) for r in exposure(n, z, age))
        )
        for row in it:
            if w is None:
                w = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                w.writeheader()
            w.writerow(row)
