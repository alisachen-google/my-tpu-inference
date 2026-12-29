"""Compare production PP8 and unified launches on matched attention work.

Run beside aggp29.final, peer-long48ex.r28 and ewave29/ in the analysis
directory, see unified_prefill29 and rowfit29. BASE points at the archive.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np

from kernel_spill29 import read
from trip29 import measure
from unified_rows29 import reconstruct


def group(mask, bucket, rows, new, host, work, exact, token_width, work_width):
    groups = defaultdict(list)
    for i in np.flatnonzero(mask):
        if bucket[i] != 8192 or (exact and (rows[i] != 1 or new[i] != 8192)):
            continue
        groups[
            rows[i],
            (new[i] - 1) // token_width,
            int(work[i] // work_width),
            host[i] > 0,
        ].append(i)
    return groups


def compare(agg, pp, trips, exact=True, strict=False, token_width=1, work_width=1):
    lo, hi = np.ceil(pp.x[0, 0]), np.floor(pp.x[0, 0] + 900)
    a_mask = agg.strict if strict else agg.mask
    a_mask = a_mask & (agg.t >= lo) & (agg.end <= hi)
    p_mask = (
        (pp.w == pp.hi) & (pp.x[:, 0] >= lo) & (pp.x[:, 0] + pp.x[:, 10] * 0.001 <= hi)
    )
    x = pp.x
    a = group(
        a_mask,
        agg.bucket,
        agg.rows,
        agg.new,
        agg.host,
        agg.work,
        exact,
        token_width,
        work_width,
    )
    p = group(
        p_mask, x[:, 9], x[:, 1], x[:, 2], x[:, 4], pp.w, exact, token_width, work_width
    )
    weights = {k: min(len(a[k]), len(p[k])) for k in a.keys() & p.keys()}
    print(
        "exact, strict, bins, cells, weight",
        exact,
        strict,
        token_width,
        work_width,
        len(weights),
        sum(weights.values()),
    )
    ams = np.column_stack([agg.new, agg.work / 1e9, agg.ms.mean(1), agg.span])
    pms = np.column_stack(
        [x[:, 2], pp.w / 1e9, x[:, 10:18].mean(1), trips[:, 2], x[:, 10], trips[:, 3:]]
    )

    def weighted(v, g):
        return np.array(
            [v[g[k]].mean(axis=0) for k in weights for _ in range(weights[k])]
        )

    wa, wp = weighted(ams, a), weighted(pms, p)
    if exact:
        assert np.allclose(wa[:, :2], wp[:, :2], rtol=0, atol=1e-12)
    for label, data in [("AGG", wa), ("PP", wp)]:
        print(
            label,
            "new, Gpairs, mean ms, span ms, optional PP0, service, first, busy, late, other, signed overlap",
            data.mean(0).round(4),
        )
        if exact and not strict:
            slope, constant = np.polyfit(data[:, 1], data[:, 2], 1)
            ctx = data[:, 1] * 1e9 / 8192 - 4096
            print(
                "min avg max prefix and fit ms/Gpairs, intercept",
                np.round([ctx.min(), ctx.mean(), ctx.max(), slope, constant], 3),
            )
            for m in (ctx < 65536, ctx >= 65536):
                print(
                    "weight, prefix, ms",
                    m.sum(),
                    round(ctx[m].mean(), 1),
                    round(data[m, 2].mean(), 3),
                )
    print(
        "device work per token, PP relative percent",
        round(
            100
            * (wp[:, 2].sum() / wp[:, 0].sum() / (wa[:, 2].sum() / wa[:, 0].sum()) - 1),
            3,
        ),
    )


def audit(y, run):
    pp = read(run)
    rows, fail = measure("ewave29/" + run)
    assert not fail and len(rows) == len(pp.x)
    trips = np.array([[r[i] for i in (3, 4, 9, 10, 11, 12, 13, 14, 15)] for r in rows])
    assert np.array_equal(trips[:, :2], pp.x[:, 1:3])
    assert np.max(abs(trips[:, 2] - trips[:, 3:].sum(1))) < 0.005
    compare(y, pp, trips)
    compare(y, pp, trips, strict=True)
    compare(y, pp, trips, False, False, 256, 2**24)
    compare(y, pp, trips, False, True, 256, 2**24)
    compare(y, pp, trips, False, False, 128, 2**23)


if __name__ == "__main__":
    y = reconstruct(Path("aggp29.final"), Path("peer-long48ex.r28"))
    for name in ("ex29-ppk80-1", "ex29-ppo80-1"):
        audit(y, name)
