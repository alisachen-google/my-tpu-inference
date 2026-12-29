"""Simultaneous decode backlog on pairs of TPU rank-zero logs.

Sample a whole second only if both workers report. Within that second average
each field, retaining fractional exposure. A transfer means an occupied
metadata index, not a request ready for decode. Report no transfer inference
where the worker is missing. Show one-way peer opportunities separately.
"""

import sys
from collections import defaultdict
from statistics import fmean
import dstat29 as d


def series(name, r, cap, meta, pool):
    groups = defaultdict(list)
    for t, rows, full, win, alloc, q, x, ready, live in d.dlogs(name, r):
        backed = q > 0 and rows < cap and ready == 0
        transfer = backed and live < pool and x >= meta
        can_start_another = (
            x < meta and live < pool and q == 0 and rows < cap and ready == 0
        )
        groups[int(t)].append(
            (
                rows,
                q,
                x,
                ready,
                live,
                full,
                alloc,
                backed,
                transfer,
                can_start_another,
                q + x + ready + rows,
                max(0, cap - rows),
                max(0, min(meta - x, pool - live)),
                x >= meta,
                live >= pool,
            )
        )
    return {t: tuple(map(fmean, zip(*v))) for t, v in groups.items()}


def compare(name, cap, meta, pool):
    role1, role2 = d.roles(name)
    X, Y = (series(name, r, cap, meta, pool) for r in (role1, role2))
    secs = sorted(X.keys() & Y.keys())
    print(
        name,
        "seconds both",
        len(secs),
        "single",
        len(X.keys() ^ Y.keys()),
        "cap",
        cap,
        meta,
        pool,
    )

    def avg(func):
        return round(fmean(func(X[t], Y[t]) for t in secs), 3)

    def s(func):
        return round(sum(func(X[t], Y[t]) for t in secs), 2)

    for label, a, b in [("D1", X, Y), ("D2", Y, X)]:
        sums = [round(fmean(a[t][i] for t in secs), 3) for i in range(15)]
        print(
            label,
            "run q tr ready live used pre_alloc spare meta_only room total unused free_tr x_full pool_full",
            *sums,
        )
        print(
            " meta_only(s), peer_room(s), peer_no_q(s), peer_spare_q(s), peer_pool_full(s), unused_row_seconds, peer_room_unused",
            *(
                round(sum(a[t][8] * f(b[t]) * g(a[t]) for t in secs), 1)
                for f, g in [
                    (lambda x: 1, lambda x: 1),
                    (lambda x: x[9], lambda x: 1),
                    (lambda x: x[1] == 0, lambda x: 1),
                    (lambda x: x[7], lambda x: 1),
                    (lambda x: x[14], lambda x: 1),
                    (lambda x: 1, lambda x: x[11]),
                    (lambda x: x[9], lambda x: x[11]),
                ]
            ),
        )
    print(
        "simultaneous meta_only, abs queue imbalance, abs rows imbalance, abs total skew, both no queue, full-ready overlap",
        s(lambda a, b: a[8] * b[8]),
        avg(lambda a, b: abs(a[1] - b[1])),
        avg(lambda a, b: abs(a[0] - b[0])),
        avg(lambda a, b: abs(a[10] - b[10])),
        s(lambda a, b: not (a[1] + b[1])),
        s(lambda a, b: int(a[3] > 0 and b[0] < cap) + int(b[3] > 0 and a[0] < cap)),
    )


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        n, *dims = spec.split(":")
        compare(n, *map(int, dims))
