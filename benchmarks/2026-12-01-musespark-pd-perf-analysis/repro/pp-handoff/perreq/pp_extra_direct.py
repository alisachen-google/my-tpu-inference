"""Conditional time overlap from reserving additional D receive rows.

Assign the extra rows in order of observed offer time. A row advanced by d occupies an extra seat
for d seconds, up to the recorded offer. No request can precede routing.
Every existing seat stays committed until its original release. Neither
P execution nor transport is rescheduled, so this screen cannot establish
causality or latency savings.
"""

import csv
from heapq import heapreplace
from pathlib import Path
import sys

import numpy as np
from pp_result_wait import weights
from pp_prefill_demand import cover


def advance(lower, offered, slots):
    if np.any(lower > offered) or slots < 0:
        raise ValueError("Invalid demand interval")
    if slots == 0:
        return np.zeros_like(lower)
    if slots >= len(lower):
        return offered - lower
    end = [-np.inf] * slots
    saved = np.zeros_like(lower)
    for i in np.argsort(offered, kind="stable"):
        t = max(lower[i], end[0])
        if offered[i] > t:
            saved[i] = offered[i] - t
            heapreplace(end, offered[i])
    return saved


def earlier(routes, offers, q, capacity, exact):
    t, r, p, tr, w = q[:, :5].T
    held = r + tr + w
    matches = (held == capacity) if exact else (held >= capacity)
    pressure = t[(p > 0) & matches]
    j = np.searchsorted(pressure, routes, side="left")
    return np.minimum(offers, np.r_[pressure, np.inf][j])


def scan(x, a, valid, g, c, rank, cap, extra, slots, trigger, age=0.5):
    lo = x[:, 1].min() + 60
    hi = x[:, 5].max() - 60
    mask = valid & (x[:, 0] == rank)
    row = x[mask]
    t0 = a[mask, 5]
    first = row[:, 5]
    assert np.all(first >= t0)
    route, offer = row[:, 1], row[:, 2]
    assert np.all(route <= offer) and np.all(offer <= t0)
    day = int(x[0, 1] // 86400) * 86400
    st = c[:, 0] + day
    assert st[0] < lo < hi < st[-1] and c[:, 2].max() == cap
    enter = st[1:][(c[:-1, 3] > c[:-1, 2]) & (c[:-1, 1] < 50)]
    edge = np.r_[enter, np.inf][np.searchsorted(enter, t0)]
    cut = np.minimum(first, edge)
    if trigger == "route":
        start = route
    elif trigger in ("pressure", "exact"):
        start = earlier(route, offer, g[rank], cap + extra, trigger == "exact")
    else:
        raise ValueError("Unknown trigger")
    shift = advance(start, offer, slots)
    assert np.all(shift >= 0) and np.all(offer - shift >= route - 1e-6)
    # Keep transfer and wait to the next observed row addition, separately
    # from the zero added delay and observed client-first delay cases.
    left = t0 - shift
    earliest = cut - shift
    from_client = first - shift
    knots = np.unique(
        np.concatenate(
            (
                [lo, hi],
                st,
                t0,
                cut,
                left,
                first,
                from_client,
                earliest,
                offer,
                offer - shift,
                *(q[:, 0] + s for q in g for s in (-age, 0.0, age)),
            )
        )
    )
    knots = knots[(knots >= lo) & (knots <= hi)]
    dt = np.diff(knots)
    t = knots[:-1] + dt * 0.5
    _, _, ok, pair = weights(g, t, age, cap)
    j = np.searchsorted(st, t, side="right") - 1
    room = (cap - np.maximum(c[j, 2], c[j, 3])) * (c[j, 1] <= 50)
    spare = np.minimum(room, pair[rank]) * ok
    held = cover(t0, cut, t)
    free = np.maximum(0.0, spare - held)
    occupied = cover(offer - shift, offer, t)
    assert occupied.max() <= slots and occupied.min() >= 0

    def mass(begin, end):
        return float(dt @ np.minimum(free, cover(begin, end, t)))

    return dict(
        rank=rank,
        cap=cap,
        extra=extra,
        trigger=trigger,
        slots=slots,
        age=age,
        matched=len(row),
        moved=int((shift > 0).sum()),
        shift_s=shift.sum(),
        seats_peak=int(occupied.max()),
        seats_s=dt @ occupied,
        vacant_row_s=dt @ spare,
        uncovered_row_s=dt @ free,
        pp7_row_s=mass(left, t0),
        next_row_s=mass(earliest, cut),
        client_row_s=mass(from_client, first),
    )


def run(base, mass, clocks, name, extra):
    z = np.load(base / (name + ".ext.npz"))
    x, a = z["x"], z["ages"]
    valid = np.load(mass / (name + ".edge.mass.npz"))["valid"]
    g = [z["q0"], z["q1"]]
    (cap,) = {int(q[:, 1].max()) for q in g}
    for rank, tag in enumerate(("decode", "decode2")):
        c = np.load(clocks / (name + "." + tag + ".cycle86.npy"))
        for trigger in ("route", "pressure", "exact"):
            for slots in (1, 2, 4, 8, len(x)):
                ages = (0.25, 0.5, 1.0) if slots == 8 else (0.5,)
                for age in ages:
                    row = scan(x, a, valid, g, c, rank, cap, extra, slots, trigger, age)
                    row["slots"] = slots if slots != len(x) else "all"
                    yield dict(run=name, **row)


if __name__ == "__main__":
    base, mass, clock = map(Path, sys.argv[1:4])
    writer = None
    for item in sys.argv[4:]:
        n, k = item.split("=")
        for row in run(base, mass, clock, n, int(k)):
            if writer is None:
                writer = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(
                {
                    k: (round(v, 7) if isinstance(v, (float, np.floating)) else v)
                    for k, v in row.items()
                }
            )
            sys.stdout.flush()
