"""Calibrate PP0 bootstrap and waiting windows against exact batch counters."""

import csv
import gzip
import re
import sys
from pathlib import Path

import numpy as np

from pp_touch_index import trace

BATCH = re.compile(
    rb" PP0 PID[^\]]*\] Prefill batch, #new-seq: (\d+), #new-token: (\d+).*?#queue-req: (\d+).*?#bootstrap-req: (\d+)"
)


def select(x, raw):
    candidates = np.flatnonzero((raw[:, 0] == x[0, 1]) & (raw[:, 1] == x[0, 2]))
    (j,) = [k for k in candidates if np.array_equal(x[:, 1:3], raw[k : k + len(x), :2])]
    return int(j), raw[j : j + len(x), 2:4]


def count(lo, hi, t):
    start = np.searchsorted(t, lo - 1e-6)
    end = np.searchsorted(t, hi - 1e-6)
    start = np.minimum(start, end)
    return (
        np.bincount(start, minlength=len(t) + 1)
        - np.bincount(end, minlength=len(t) + 1)
    ).cumsum()[:-1]


def compare(logdir, stages, mass, clients, rows, name):
    y, t, idx = trace(stages, mass, clients, name)
    x = np.load(rows / (name + ".rows.npz"))["x"]
    with gzip.open(logdir / (name + ".prefill.gz"), "rb") as f:
        raw = np.array(
            [m.groups() for line in f if (m := BATCH.search(line))], dtype=int
        )
    j, gauge = select(x, raw)
    np.testing.assert_array_equal(gauge[:, 0], x[:, 5])
    keep = (t >= y[:, 1].min() + 60) & (t <= y[:, 4].max() - 60)
    route, offer, leave, first, step = idx[y[:, 11] == 1].T
    starts = np.bincount(step.astype(int), minlength=len(t))
    for what, lo, hi, k, add in (
        ("boot_route", route, leave, 1, 0),
        ("boot_offer", offer, leave, 1, 0),
        ("wait", leave, first, 0, 0),
        ("wait_with_head", leave, first, 0, starts),
    ):
        approx = (count(lo, hi, t) + add)[keep]
        target = gauge[keep, k]
        residual = approx - target
        yield dict(
            run=name,
            match=what,
            batches=len(x),
            offset=j,
            in_scope=sum(keep),
            observed=target.mean(),
            estimated=approx.mean(),
            correlation=np.corrcoef(target, approx)[0, 1],
            mae=np.mean(abs(residual)),
            p90_abs=np.quantile(abs(residual), 0.9),
            same=np.mean(residual == 0),
            within_one=np.mean(abs(residual) <= 1),
        )


if __name__ == "__main__":
    args = list(map(Path, sys.argv[1:6]))
    w = None
    for n in sys.argv[6:]:
        for row in compare(*args, n):
            if w is None:
                w = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                w.writeheader()
            w.writerow(
                {
                    k: round(v, 7) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )
        sys.stdout.flush()
