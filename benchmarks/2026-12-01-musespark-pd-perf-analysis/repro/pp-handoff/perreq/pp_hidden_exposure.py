"""How much empty D time overlaps moving a validated tail to an earlier step?

This is an oracle overlap screen with a fixed original trace. It assumes a
successful restore and no delays to other requests. Delay from the old PP7
finish to first token includes D work and queueing. Zero post time and an
uncapped horizon give deliberately optimistic sensitivity cases.
"""

from pathlib import Path
from collections import defaultdict
import csv
import sys
import numpy as np
from pp_prefill_demand import cover, queue
from pp_hidden_join import loaded, check
from pp_room_phases import events


def exposure(name, z, ends, moves):
    x, a = z["x"], z["ages"]
    qs = [z["q0"], z["q1"]]
    (cap,) = {int(g[:, 1].max()) for g in qs}
    day = int(x[0, 1] // 86400) * 86400
    pp = ends[:, 7] + day
    known = a[:, 0] >= 0
    assert np.allclose(pp[a[known, 1].astype(int)], a[known, 5], atol=2e-6, rtol=0)
    lo = x[:, 1].min() + 60
    hi = x[:, 5].max() - 60
    for (tag, scope), seq in sorted(moves.items()):
        step, rid = np.asarray(seq, dtype=int).reshape(-1, 2).T
        assert len(set(step)) == len(step) == len(set(rid))
        pending = x[rid, 5] - a[rid, 5]
        for lag in ("instant", "observed", "extra"):
            start = pp[step] + (0 if lag == "instant" else np.maximum(pending, 0))
            if lag == "extra":
                start += 1
            for horizon in (1, 5, 30, 0):
                end = x[rid, 5]
                if horizon:
                    end = np.minimum(end, start + horizon)
                end = np.maximum(start, end)
                span = np.unique(
                    np.concatenate(
                        (
                            [lo, hi],
                            start,
                            end,
                            *[g[:, 0] for g in qs],
                            *[g[:, 0] + 0.5 for g in qs],
                        )
                    )
                )
                span = span[(lo <= span) & (span <= hi)]
                dt = np.diff(span)
                at = span[:-1] + dt / 2
                gauges = [queue(g, at, 0.5) for g in qs]
                valid = gauges[0][0] & gauges[1][0]
                total = hit = dry = all_idle = 0.0
                pos = vac = 0
                for d, g in enumerate(qs):
                    take = x[rid, 0] == d
                    active = cover(start[take], end[take], at)
                    seen, (run, _, tr, ready) = gauges[d]
                    idle = np.maximum(0, cap - run) * valid
                    hungry = idle * (tr > 0) * (ready == 0)
                    total += dt @ hungry
                    hit += dt @ np.minimum(hungry, active)
                    all_idle += dt @ np.minimum(idle, active)
                    dry += dt @ (active * valid)
                    seen, (run, _, tr, ready) = queue(g, start[take], 0.5)
                    within = (
                        (start[take] >= lo)
                        & (start[take] < hi)
                        & (start[take] < end[take])
                    )
                    pos += int((within & seen).sum())
                    vac += int(
                        (within & seen & (run < cap) & (ready == 0) & (tr > 0)).sum()
                    )
                yield dict(
                    run=name,
                    mode=tag,
                    scope=scope,
                    lag=lag,
                    horizon=horizon,
                    candidates=len(rid),
                    first_seen=pos,
                    first_vacant=vac,
                    observed=round(dry, 5),
                    with_space=round(all_idle, 5),
                    with_hunger=round(hit, 5),
                    total_hunger=round(total, 5),
                    lead_median=round(float(np.median(end - start)), 5)
                    if len(rid)
                    else "",
                    lead_p90=round(float(np.quantile(end - start, 0.9)), 5)
                    if len(rid)
                    else "",
                )


if __name__ == "__main__":
    base, demand, clocks, diag, tracks = map(Path, sys.argv[1:])
    w = None
    for f in sorted(demand.glob("*.ext.npz")):
        n = f.name.split(".")[0]
        z = dict(np.load(f))
        marks = events(clocks / (n + ".cri"))
        rows = dict(np.load(base / (n + ".rows.npz")))
        info = {}
        list(loaded(n, z, info, marks, np.load(diag / (n + ".diag.npy"))))
        moves = defaultdict(list)
        counts = list(check(n, z, rows, info["candidate"], moves=moves))
        for item in counts:
            if item["lag"] == 0.25 and item["unique"] and item["limit"] != "top":
                assert item["changes"] == len(moves[item["limit"], item["scope"]])
        ends = np.load(tracks / (n + ".pp.npz"))["ends"]
        for row in exposure(n, z, ends, moves):
            if w is None:
                w = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                w.writeheader()
            w.writerow(row)
