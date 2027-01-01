"""Compute service-row concentration under candidate dispatches. No latency prediction."""

import csv
from pathlib import Path
import sys

import numpy as np

from pp_peer_carry import exposure, load
from pp_peer_queues import place


def summary(d, y, cap, picks, extra=16, with_queue=True, propagate=True):
    routes = np.asarray(d["routes"])
    rows = np.array([r[:3] for r in d["rows"]])
    side, policy = picks.T
    assert len(side) == len(rows) and min(side) == 0 and max(side) == 1
    old = routes[:, 0].astype(int)
    changed = side != old
    assert np.all((policy < 0) == (routes[:, 2] < 0))
    result = dict(
        changed=int(changed.sum()),
        new_changes=int((changed & (policy < 0)).sum()),
        spills=int((policy == 1).sum()),
    )
    # Stable order for the earlier page-replay model. Keep equal time ties
    # within each original worker in their recorded index order.
    order = []
    costs = []
    for k in (0, 1):
        idx = np.flatnonzero(side == k)
        idx = idx[np.argsort(y["start"][idx], kind="stable")]
        order.append(idx)
        a, b, e = rows[idx].T
        costs.append(
            [(e - b).sum() / 1e6, exposure(b, e, cap), exposure(a, e, cap + extra)]
        )
    costs = np.array(costs)
    result.update(
        heavier=max(costs[:, 0]), over=costs[:, 1].sum(), held=costs[:, 2].sum()
    )
    if with_queue:
        sched, delay = place(d, y, order, cap, extra=extra, propagate=propagate)
        result.update(
            shifted=int((delay[:, 1] > 1e-5).sum()),
            admit_shift=delay[:, 0].sum(),
            mean_shift=delay[:, 1].mean(),
            p90_shift=np.quantile(delay[:, 1], 0.9),
            peak_shift=delay[:, 1].max(),
            end_shift=(sched[:, 2].max() - rows[:, 2].max()) / 1e6,
        )
    else:
        sched = None
    return result, order, sched


def main():
    data, folder = map(Path, sys.argv[1:3])
    w = None
    for name in sys.argv[3:]:
        d, y, cap, _ = load(data, data, name)
        for path in sorted(folder.glob(name + ".*.picks.npy")):
            mode = path.name.split(".")[1]
            picks = np.load(path)
            stats, _, _ = summary(d, y, cap, picks)
            if mode == "ref":
                assert not stats["changed"] and stats["peak_shift"] < 1e-5
            row = dict(run=name, mode=mode, cap=cap, **stats)
            if w is None:
                w = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                w.writeheader()
            w.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
