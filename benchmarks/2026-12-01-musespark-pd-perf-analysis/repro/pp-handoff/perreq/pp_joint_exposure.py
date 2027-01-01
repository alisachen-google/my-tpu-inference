"""Intersect actual PP0 recall intervals, per-stage PJRT and D slot snapshots.
Use interval unions, including when concurrent pulls go to the same decode.
These associations cannot establish a causal speedup.
"""

import sys
from pathlib import Path
import csv
import numpy as np
from pp_joint_diag import one
from pp_prefill_demand import cover
from pp_result_wait import weights


def intersect(name, compact, clock, stages, diag, steps, mass):
    ep = {}
    verified = one(name, compact, clock, stages, diag, steps, mass, ep)
    assert len(ep) == sum(x["strict"] for x in verified)
    z = np.load(stages / "strict" / (name + ".ext.npz"))
    x, a = z["x"], z["ages"]
    channels = [z["q0"], z["q1"]]
    (cap,) = {int(v[:, 1].max()) for v in channels}
    day = int(x[:, 1].min() // 86400) * 86400
    device = np.load(stages / (name + ".stages.npz"))["v"] + day
    records = np.asarray(list(ep.values()))
    ids = np.asarray(list(ep))
    assert np.all(np.abs(a[ids, 2] - device[a[ids, 0].astype(int), 0, 0]) < 1e-5)
    start, end, insert, stable = records.T
    assert np.all(start <= end) and np.all(end <= x[ids, 3])
    assert np.all(start >= x[ids, 2])
    ttl = x[ids, 5] - x[ids, 1]
    rank = x[ids, 0]
    lo, hi = x[:, 1].min() + 60, x[:, 5].max() - 60
    busy0 = device[:, 0, 1:3]
    busy7 = device[:, 7, 1:3]
    for limit in (0.25, 0.5, 1.0):
        edges = np.unique(
            np.concatenate(
                (
                    [lo, hi],
                    start,
                    end,
                    x[ids, 2],
                    x[ids, 3],
                    x[:, 3],
                    x[:, 5],
                    busy0.ravel(),
                    busy7.ravel(),
                    *(
                        q[:, 0] + offset
                        for q in channels
                        for offset in (-limit, 0.0, limit)
                    ),
                )
            )
        )
        edges = edges[(edges >= lo) & (edges <= hi)]
        dt = np.diff(edges)
        t = edges[:-1] + dt / 2
        active0 = cover(*busy0.T, t) > 0
        active7 = cover(*busy7.T, t) > 0
        valid, prev, bounded, after = weights(channels, t, limit, cap)
        wait = [bounded & (q > 0) for q in after]
        demand = wait[0] | wait[1]
        peers = [cover(x[x[:, 0] == d, 3], x[x[:, 0] == d, 5], t) > 0 for d in range(2)]

        def span(mask):
            return round(float(dt[mask].sum()), 6)

        for label, pick in [
            ("all", insert >= 0),
            ("inserted", insert == 1),
            ("unmarked", insert == 0),
            ("stable_unmarked", (insert == 0) & (stable == 1)),
        ]:
            for phase, s, e in [
                ("decision_done", start, end),
                ("offer_boot", x[ids, 2], x[ids, 3]),
            ]:
                at = cover(s[pick], e[pick], t) > 0
                match = np.zeros(len(t), bool)
                bare = np.zeros(len(t), bool)
                exposure = 0.0
                for d in (0, 1):
                    take = pick & (rank == d)
                    here = cover(s[take], e[take], t) > 0
                    match |= here & wait[d]
                    bare |= here & wait[d] & ~peers[d]
                    exposure += float(dt @ (bounded * here * after[d]))
                assert np.all(~match | (at & demand))
                yield dict(
                    name=name,
                    age=limit,
                    phase=phase,
                    group=label,
                    n=int(pick.sum()),
                    sum_s=round(float((e[pick] - s[pick]).sum()), 6),
                    wall_s=span(at),
                    pp0_busy_s=span(at & active0),
                    pp7_busy_s=span(at & active7),
                    both_clear_s=span(at & ~active0 & ~active7),
                    in_bounds_s=span(at & bounded),
                    demand_s=span(demand),
                    dest_wait_s=span(match),
                    dest_slots_s=round(exposure, 6),
                    dest_clear0_s=span(match & ~active0),
                    dest_clear07_s=span(match & ~active0 & ~active7),
                    dest_no_peer_s=span(bare),
                    route_to_first_s=round(float(ttl[pick].sum()), 6),
                )


if __name__ == "__main__":
    w = None
    for name in sys.argv[7:]:
        for out in intersect(name, *map(Path, sys.argv[1:7])):
            if w is None:
                w = csv.DictWriter(sys.stdout, list(out), lineterminator="\n")
                w.writeheader()
            w.writerow(out)
