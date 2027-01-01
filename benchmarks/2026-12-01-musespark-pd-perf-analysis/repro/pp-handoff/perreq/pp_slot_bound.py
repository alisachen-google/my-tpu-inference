"""Inverse PP schedule under fixed batch order and a compressed first-token clock.

The schedule is a necessary condition, not a simulation of end-to-end speed.
Use observed service and no IPC, dispatch, or last transfer delay by default.
Relax arrival times and storage, then report how much either would bind.
"""

import csv
import sys
from pathlib import Path

import numpy as np


def latest(work, due, width):
    """Latest start of each operation with no idle required between operations."""
    if work.ndim != 2 or work.shape[0] != len(due) or not work.shape[1]:
        raise ValueError("Shape mismatch")
    if width <= 0 or not np.all(np.isfinite(work)) or np.any(work <= 0):
        raise ValueError("Invalid window or service time")
    if not np.all(np.isfinite(due) | np.isposinf(due)) or not np.isfinite(due[-1]):
        raise ValueError("Last operation must have a deadline")
    size, stages = work.shape
    limit = np.full((size + width, stages), np.inf)
    for i in range(size - 1, -1, -1):
        lim = min(due[i], limit[i + width, 0])
        for k in range(stages - 1, -1, -1):
            lim = min(lim, limit[i + 1, k]) - work[i, k]
            limit[i, k] = lim
    return limit[:size]


def forward(work, ready, width):
    """Earliest finish respecting a release time for every PP0 step."""
    size, stages = work.shape
    if (
        ready.shape != (size,)
        or not np.isfinite(ready[0])
        or width <= 0
        or not np.all(np.isfinite(ready) | np.isneginf(ready))
    ):
        raise ValueError("First operation must have a release")
    done = np.full((size + width, stages), -np.inf)
    for i in range(size):
        lim = max(ready[i], done[i, -1])
        for k in range(stages):
            lim = max(lim, done[i + width - 1, k]) + work[i, k]
            done[i + width, k] = lim
    return done[width:]


def occupied(start, stop, lo, hi):
    """Time at each level for the union of half-open intervals, counting overlaps."""
    if len(start) != len(stop) or np.any(start > stop) or not lo < hi:
        raise ValueError("Invalid occupancy intervals")
    events, idx = np.unique(
        np.clip(np.r_[lo, hi, start, stop], lo, hi), return_inverse=True
    )
    size = len(start)
    changes = np.bincount(idx[2 : 2 + size], minlength=len(events)) - np.bincount(
        idx[2 + size :], minlength=len(events)
    )
    level = np.cumsum(changes)
    assert level[-1] == 0 and min(level) == 0
    hist = np.bincount(level[:-1], weights=np.diff(events))
    assert abs(hist.sum() - (hi - lo)) < 1e-5
    return hist / hist.sum()


def previous(y):
    # Include the previous response even when it did not have a valid PP trace.
    sequence = np.lexsort((y[:, 1], y[:, 14]))
    prev = sequence[:-1]
    now = sequence[1:]
    linked = y[prev, 14] == y[now, 14]
    done = np.full(len(y), -np.inf)
    done[now[linked]] = y[prev[linked], 4]
    assert np.all(done <= y[:, 1] + 1.0e-5)
    return done


def data(y, v):
    valid = y[:, 11] > 0
    prior = previous(y)[valid]
    j = y[valid]
    first, last = j[:, 12:14].astype(int).T
    assert (first >= 0).all() and (first <= last).all() and last.max() < len(v)
    # Align absolute seconds with the device clock before conditioning the inputs.
    midnight = y[:, 1].min() // 86400 * 86400
    start = v[: last.max() + 1, :, 1]
    done = v[: last.max() + 1, :, 2]
    assert np.max(abs(done[last, -1] - (j[:, 10] - midnight))) < 1e-5
    assert np.all(done[last, -1] <= j[:, 3] - midnight)
    assert np.all(start[first, 0] >= j[:, 2] - midnight - 1e-5)
    assert (start[1:] >= done[:-1] - 1e-5).all()
    assert (start[:, 1:] >= done[:, :-1] - 1e-5).all()
    assert (start[12:, 0] >= done[:-12, -1] - 1e-5).all()
    offset = y[:, 1].min() - midnight
    return (
        first,
        last,
        j[:, 2] - midnight - offset,
        j[:, 3] - midnight - offset,
        prior - midnight - offset,
        start - offset,
        done - offset,
    )


def replay(
    d, cap, extra, workers, factor, scale=1.0, reserve=0.0, width=12, overhead=0.0
):
    first, last, route, ft, prior, observed, done = d
    work = (done - observed) * scale + overhead
    due = np.full(len(work), np.inf)
    ft = ft / factor
    np.minimum.at(due, last, ft - reserve)
    start = latest(work, due, width)
    # Check all edges, including the 12 outstanding batch credit.
    finish = start + work
    assert (finish[:-1] <= start[1:] + 1e-5).all()
    assert (finish[:, :-1] <= start[:, 1:] + 1e-5).all()
    assert (finish[:-width, -1] <= start[width:, 0] + 1e-5).all()
    assert (finish[:, -1] <= due + 1e-5).all()
    if overhead == 0 and width >= 12 and factor == 1 and reserve == 0 and scale == 1:
        assert (start >= observed - 1e-5).all()
    # Positive gaps require requests not available at their latest possible start.
    supply = start[first, 0]
    short = route / factor - supply
    impossible = prior / factor - supply
    hist = occupied(supply, ft, 0.0, 3600 / factor)
    # Freeze releases to trace routes, then check the other end of the schedule.
    release = np.full(len(work), -np.inf)
    release[0] = min(0.0, observed[0, 0] / factor)
    np.maximum.at(release, first, route / factor)
    earliest = forward(work, release, width)
    late = earliest[last, -1] + reserve - ft
    # Lower bound even if the entire input were available at t=0.
    saturated = np.full(len(work), -np.inf)
    saturated[0] = 0.0
    free = forward(work, saturated, width)[-1, -1]
    budget = ft.max() - reserve
    gate = np.max(earliest[last, -1])
    # Forward and reverse test the same feasibility, conditioning on the origin.
    assert (late.max() <= 1e-6) == (
        short.max() <= 1e-6 and release[0] <= start[0, 0] + 1e-6
    )
    if overhead == 0 and width >= 12 and factor == 1 and scale == 1 and reserve == 0:
        assert late.max() < 1e-5
    after = late > 1e-5
    exceed = lambda n: hist[n + 1 :].sum()
    return dict(
        credit=width,
        overhead=overhead,
        budget=budget,
        stage=work.sum(axis=0).max(),
        free=free,
        free_vs_budget=free / budget,
        route_end=gate,
        route_vs_budget=gate / budget,
        excess=max(gate - budget, 0.0),
        n=len(ft),
        d=workers,
        cap=cap,
        extra=extra,
        clock=factor,
        service=scale,
        reserve=reserve,
        start=start[0, 0],
        route_early=(short > 1e-5).mean(),
        session_early=(impossible > 1e-5).mean(),
        early90=max(0.0, np.quantile(short, 0.9)),
        early_max=max(0.0, short.max()),
        wait50=np.quantile(ft - supply, 0.5),
        wait90=np.quantile(ft - supply, 0.9),
        p50_queue=np.searchsorted(hist.cumsum(), 0.5),
        p90_queue=np.searchsorted(hist.cumsum(), 0.9),
        p99_queue=np.searchsorted(hist.cumsum(), 0.99),
        max_queue=len(hist) - 1,
        extra_time=exceed(extra * workers),
        pool_time=exceed((cap + extra) * workers),
        extra16=exceed(16 * workers),
        extra24=exceed(24 * workers),
        pool24=exceed((cap + 24) * workers),
        late=after.mean(),
        late1=(late > 1).mean(),
        late5=(late > 5).mean(),
        late90=max(0, np.quantile(late, 0.9)),
        late_max=max(0, late.max()),
    )


def rows(base, stages, prices, names):
    with prices.open() as f:
        targets = {
            (r["run"], int(r["proposed_d"])): float(r["total_required"])
            for r in csv.DictReader(f)
        }
    options = {"mu84": (5, 16), "ms76": (4, 16), "nc70": (4, 16), "mt62": (3, 12)}
    for name in names:
        cap, extra = options[name.split("-")[1][2:]]
        y = np.load(base / (name + ".clients.npy"))
        v = np.load(stages / (name + ".stages.npz"))["v"]
        d = data(y, v)
        yield dict(run=name, mode="observed", **replay(d, cap, extra, 2, 1.0))
        for k in (2, 3):
            for width in (8, 12, 14, 16, 20, 24, 32):
                for label, f, sc, res, tick in [
                    ("price", targets[name, k], 1.0, 0.0, 0.0),
                    ("guard", targets[name, k], 1.0, 0.15, 0.001),
                    ("p5", targets[name, k], 0.95, 0.0, 0.0),
                    ("p10", targets[name, k], 0.90, 0.0, 0.0),
                    ("p20", targets[name, k], 0.80, 0.0, 0.0),
                ]:
                    if width in (12, 16) or label in ("price", "guard"):
                        yield dict(
                            run=name,
                            mode=label,
                            **replay(d, cap, extra, k, f, sc, res, width, tick),
                        )
        yield dict(run=name, mode="same_D", **replay(d, cap, extra, 3, 1.5))


if __name__ == "__main__":
    writer = None
    for row in rows(
        Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]
    ):
        if not writer:
            writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
            writer.writeheader()
        writer.writerow(
            {k: v if isinstance(v, str) else round(v, 7) for k, v in row.items()}
        )
