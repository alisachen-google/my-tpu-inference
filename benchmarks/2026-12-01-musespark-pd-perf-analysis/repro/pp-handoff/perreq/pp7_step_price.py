"""Profile PP0 target overruns by legal shape. Use only inferred rows and
startup slopes from the same runs. Validation is against actual time.
"""

from pathlib import Path
import sys
import csv
import numpy as np
from pp_query_groups import features
from pp_share_padding import records, model, timing, QUANTUM, BUDGET
from pp7_neighbor_cost import ends


def breakdown(n, base, table, mass):
    r = dict(np.load(table / (n + ".rows.npz")))
    x = r["x"]
    f = features(x, r["rows"], r["ladder"], float(r["slope"]))
    old, new = f["original"], f["grouped"]
    time = f["time"]
    valid = f["valid"]
    cap = 300
    b, rows, holders = records(r)
    c = model(r)
    sx = dict(np.load(base / (n + ".ext.npz")))
    m = dict(np.load(mass / (n + ".edge.mass.npz")))
    end, _ = ends(rows, sx["x"], sx["ages"], m["valid"])
    weight = np.bincount(
        sx["ages"][m["valid"], 1].astype(int), m["total"][m["valid"]], minlength=len(x)
    )
    mid = np.zeros(len(x), int)
    can = np.zeros(len(x), bool)
    potential = np.zeros(len(x))
    solo = x[:, 1] == 1
    known = np.zeros(len(x), bool)
    for j, seq in holders.items():
        for i, (p, w) in seq.items():
            if i - 1 not in seq or i + 1 not in seq or solo[i]:
                continue
            assert mid[i] == 0
            mid[i] = w
            if j not in end:
                continue
            known[i] = True
            other = [(pi, wi, ji) for pi, wi, ji in rows[i] if ji != j]
            if w <= QUANTUM:
                continue
            # For this screen check only the original continuing cap, not
            # whether all neighbors are clear at decision time.
            allow = c.chunk(p, end[j] - p, 0, 0.0, 0.0, BUDGET, 0)
            if allow >= w:
                can[i] = True
                potential[i] = timing(c, p, w, other) - timing(c, p, w - QUANTUM, other)
    old_hi = old > cap
    new_hi = new > cap
    observed = time > cap
    extra = new_hi & ~old_hi
    masks = {
        "all": valid,
        "solo": solo,
        "mixed": ~solo,
        "other": ~solo & (mid == 0),
        "middle": mid > 0,
        "min": mid == QUANTUM,
        "may_cut": can,
        "smaller": (mid > QUANTUM),
        "known": known,
        "threshold": extra,
        "overrun": observed,
        "timely": ~observed,
        "short_only": np.bincount(
            r["rows"][:, 0].astype(int), r["rows"][:, 2] >= 4096, minlength=len(x)
        )
        == 0,
        "large": x[:, 9] >= 6144,
        "multi": x[:, 1] >= 3,
    }
    for tag, sel in masks.items():
        q = sel & valid

        def count(flag):
            return int(np.sum(flag & q))

        def total(array, filt=q):
            return round(float(array[q & filt].sum()), 6)

        def error(a, prob=0.95):
            return (
                round(float(np.quantile(abs(a[q] - time[q]), prob)), 6)
                if np.any(q)
                else 0.0
            )

        yield dict(
            run=n,
            group=tag,
            n=count(q),
            old_hi=count(old_hi),
            new_hi=count(new_hi),
            observed=count(observed),
            old_true=count(observed & old_hi),
            new_true=count(observed & new_hi),
            extra=count(extra),
            extra_true=count(extra & observed),
            median_error=error(new, 0.5),
            old_p95=error(old),
            new_p95=error(new),
            exposed=total(weight),
            miss=total(weight, observed & ~old_hi),
            caught=total(weight, observed & extra),
            active=total(weight, observed & extra & can),
            all_ms=total(time),
            excess_ms=total(np.maximum(time - cap, 0)),
            rescued_ms=total(np.maximum(time - cap, 0), observed & extra),
            shave_ms=total(potential, observed & extra),
            above=total(time, new_hi),
            pred_ms=total(new, new_hi),
            orig_ms=total(old, new_hi),
        )


if __name__ == "__main__":
    w = None
    for n in sys.argv[4:]:
        for r in breakdown(n, *map(Path, sys.argv[1:4])):
            if w is None:
                w = csv.DictWriter(sys.stdout, fieldnames=list(r), lineterminator="\n")
                w.writeheader()
            w.writerow(r)
