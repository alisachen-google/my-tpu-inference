"""Decode receiving-slot pressure at vacant and occupied generation rows.

CRI queue gauges bracket each interval. A full request index pool with work
in preallocation is necessary for some slot stalls, but does not establish
handshake readiness or prove that an extra slot can avoid a vacancy.
"""

import csv
from pathlib import Path
import sys

import numpy as np

from pp_result_wait import weights


def since(t, times, mask):
    """Seconds since an eligible observation strictly before t."""
    rec = times[mask]
    if not len(rec):
        return np.full(t.shape, np.inf)
    idx = np.searchsorted(rec, t, side="left")
    return t - np.r_[-np.inf, rec][idx]


def quantify(gauges, cycles, rank, lo, hi, day, cap, extra, age=0.5):
    v = gauges[rank]
    st = cycles[:, 0] + day
    assert st[0] < lo < hi < st[-1] and np.all(np.diff(st) >= 0)
    assert np.all(np.diff(v[:, 0]) >= 0) and cap == int(cycles[:, 2].max())
    cuts = np.unique(
        np.concatenate(
            ([lo, hi], st, *[q[:, 0] + s for q in gauges for s in (-age, 0.0, age)])
        )
    )
    cuts = cuts[(cuts >= lo) & (cuts <= hi)]
    dt = np.diff(cuts)
    t = cuts[:-1] + 0.5 * dt
    _, _, ok, pair = weights(gauges, t, age, cap)
    j = np.searchsorted(st, t, side="right") - 1
    stable = cycles[j, 1] <= 50.0
    room = cap - np.maximum(cycles[j, 2], cycles[j, 3])
    assert min(room) >= 0
    use = ok & stable
    empty = np.minimum(room, pair[rank]) * use
    wide = dt * empty
    available = dt * use
    ceiling = cap + extra
    s, r, p, tr, ready = v[:, :5].T
    held = r + tr + ready
    i = np.searchsorted(s, t, "left")
    i = i.clip(min=1, max=len(s) - 1)

    def both(x):
        return x[i - 1] & x[i]

    def observed(x):
        return float(available @ both(x))

    def vacancy(x):
        return float(wide @ both(x))

    high = held >= ceiling
    exact = held == ceiling
    queued = p > 0
    stalled = high & queued
    slots = exact & queued
    mask = (s >= lo) & (s < hi)
    result = dict(
        rank=rank,
        cap=cap,
        extra=extra,
        age=age,
        secs=hi - lo,
        visible_s=available.sum(),
        vacant_row_s=wide.sum(),
        gauges=mask.sum(),
        overshoot=((held > ceiling) & mask).sum(),
        highest=int(held[mask].max()),
        held_s=observed(high),
        both_exact_s=observed(exact),
        lower4_s=observed(held > ceiling - 4),
        waiting_s=observed(queued),
        pressure_s=observed(stalled),
        exact_pressure_s=observed(slots),
        pressure_ready_s=observed(stalled & (ready > 0)),
        pressure_dry_s=observed(stalled & (ready == 0)),
        pressure_generating_s=observed(stalled & (r == cap)),
        pressure_row_s=vacancy(stalled),
        exact_pressure_row_s=vacancy(slots),
        early4_row_s=vacancy((held > ceiling - 4) & queued),
        overlap_wait_row_s=vacancy(queued),
    )
    assert result["exact_pressure_row_s"] <= result["pressure_row_s"] + 1e-7
    assert result["pressure_row_s"] <= result["vacant_row_s"] + 1e-7
    for label, selection in (("at", stalled), ("strict", slots)):
        age_sec = since(t, s, selection)
        for lag in (0.5, 1, 2, 5, 10, 20):
            result[f"{label}_{int(lag * 1000)}ms_row_s"] = float(
                wide @ (age_sec <= lag)
            )
    return result


def run(ext, clock, n, extra):
    z = np.load(ext / (n + ".ext.npz"))
    g = [z["q0"], z["q1"]]
    x = z["x"]
    day = int(x[0, 1] // 86400) * 86400
    lo, hi = x[:, 1].min() + 60.0, x[:, 5].max() - 60.0
    (cap,) = {int(q[:, 1].max()) for q in g}
    for k, key in enumerate(("decode", "decode2")):
        c = np.load(clock / (n + "." + key + ".cycle86.npy"))
        for age in (0.25, 0.5, 1.0):
            yield dict(run=n, **quantify(g, c, k, lo, hi, day, cap, extra, age))


if __name__ == "__main__":
    ext, clock = map(Path, sys.argv[1:3])
    writer = None
    for item in sys.argv[3:]:
        n, k = item.split("=")
        for row in run(ext, clock, n, int(k)):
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
