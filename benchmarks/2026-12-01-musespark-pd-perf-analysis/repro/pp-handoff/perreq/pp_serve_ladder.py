"""Small concurrency sweeps on the existing soft admission limit with no bypass."""

import csv
import sys
from pathlib import Path

import numpy as np

from pp_serve_events import run, stats, sticky
from pp_serve_grid import models


def screen(x, w, t, ds, cap, floor):
    for rule in (0, *range(196608, 1114113, 65536)):
        low = floor if rule else cap
        for q in (False, True):
            r = run(x, w, t, ds, cap, queued=q, floor=low, budget=rule)
            a = stats(x, w, r, queued=q)
            yield dict(
                cap=cap,
                floor=low,
                budget=rule,
                mode="saturated" if q else "recorded",
                frac2=r[2][2] / r[2].sum(),
                frac3=r[2][3] / r[2].sum(),
                **a,
            )


def main():
    clients, clocks = map(Path, sys.argv[1:3])
    names = sys.argv[3:]
    out = None
    for n in names:
        for model in ("local", "pooled", "uniform", "fine"):
            x, w, _, t = models(clients, clocks, n, names, model)
            for method, ds in [("orig", x[:, 0]), ("pin3", sticky(x, 3))]:
                for cap, floor in [(3, 2), (4, 2)]:
                    for row in screen(x, w, t, ds, cap, floor):
                        row = dict(name=n, profile=model, placement=method, **row)
                        if out is None:
                            out = csv.DictWriter(
                                sys.stdout, fieldnames=list(row), lineterminator="\n"
                            )
                            out.writeheader()
                        out.writerow(
                            {
                                k: round(v, 7)
                                if isinstance(v, (float, np.floating))
                                else v
                                for k, v in row.items()
                            }
                        )
                sys.stdout.flush()


if __name__ == "__main__":
    main()
