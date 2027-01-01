"""Timing of reservation and pressured spare returns on a fixed event stream."""

import argparse
import collections
import contextlib
import csv
import sys
import time
from pathlib import Path

import leaf_replay
import numpy as np
import storesize

from pp_window_geometry import actual, geometry, solve


def prepare(name, run):
    link, _ = actual(name, run)
    for (j, i), g in link.items():
        k, br, ends = run.calls[j][i]
        if geometry(ends) == g:
            continue
        v = solve(len(br), *g, ends, "prior")
        if v:
            run.calls[j][i] = (k, br, v)


def timed(run, path):
    m = storesize.load_store(str(path))
    cls = m.StageLayoutStore
    reserve = cls.reserve
    reclaim = cls._reclaim_spares
    clocks = collections.defaultdict(list)
    redirect = []

    def instrument(s, *a, **kw):
        begin = time.perf_counter_ns()
        x = reserve(s, *a, **kw)
        elapsed = time.perf_counter_ns() - begin
        clocks["reserve"].append(elapsed / 1000)
        return x

    def pressure(s, n, **kw):
        if s._windows.free() >= n:
            return reclaim(s, n, **kw)
        t = time.perf_counter_ns()
        x = reclaim(s, n, **kw)
        elapsed = time.perf_counter_ns() - t
        clocks["pressure"].append(elapsed / 1000)
        return x

    cls.reserve = instrument
    cls._reclaim_spares = pressure
    for calls in run.calls:
        store, obs = run.replay(m, calls, 47520, 495)
        redirect.append(store.stats.get("window_reclaim_reordered", 0))
    for k in ("reserve", "pressure"):
        v = np.array(clocks[k])
        if not len(v):
            continue
        yield dict(
            operation=k,
            reordered=sum(redirect),
            n=len(v),
            us=v.sum(),
            p50=np.median(v),
            p95=np.quantile(v, 0.95),
            p99=np.quantile(v, 0.99),
            maximum=v.max(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("arm", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--reps", type=int, default=3)
    a = p.parse_args()
    wr = None
    for i, n in enumerate(a.names):
        with contextlib.redirect_stdout(sys.stderr):
            run = leaf_replay.load(n)
        prepare(n, run)
        for trial in range(a.reps):
            for treatment in [(trial + i) % 2, 1 - (trial + i) % 2]:
                for v in timed(run, a.arm if treatment else a.control):
                    d = dict(
                        run=n,
                        trial=trial,
                        candidate=treatment,
                        **{
                            k: round(float(v), 4) if isinstance(v, np.floating) else v
                            for k, v in v.items()
                        },
                    )
                    if wr is None:
                        wr = csv.DictWriter(
                            sys.stdout, fieldnames=list(d), lineterminator="\n"
                        )
                        wr.writeheader()
                    wr.writerow(d)
                    sys.stdout.flush()
        del run
