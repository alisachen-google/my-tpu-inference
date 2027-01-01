"""Couple the extra D-seat screen to the observed PP8 dependency graph.

At unchanged PP order, a faster decode offer can matter only if it starts
a row in a known bundle and the boot constraint is active or newly exposed.
Do not shorten other stage residuals. The model allows no new batching,
overtaking, DMA contention, or service changes.
"""

import csv
from pathlib import Path
import sys

import numpy as np

from pp_credit_exposure import events
from pp_extra_direct import advance, earlier
from pp_prefill_demand import cover
from pp_result_wait import weights


def ends(v, boot, proposals, limit):
    _, run, done, prev = v.transpose(2, 0, 1)
    base = np.column_stack((np.r_[prev[:12, 0], done[:-12, -1]], done[:, :-1]))
    base[:, 0] = np.maximum(base[:, 0], boot)
    step = done - np.maximum(base, prev)
    assert step[12:].min() > 0
    assert limit >= 12 and limit < 32
    # Vectorize over all configurations. The first 32 observed ends provide
    # the same dependencies for every case, including the unchanged check.
    out = np.broadcast_to(done[:, :, None], (*done.shape, proposals.shape[1])).copy()
    for i in range(32, len(v)):
        t = np.maximum(out[i - limit, -1], proposals[i])
        for k in range(8):
            t = np.maximum(t, out[i - 1, k]) + step[i, k]
            out[i, k] = t
    delta = done[:, :, None] - out
    if limit == 12:
        assert np.abs(delta[:, :, 0]).max() < 1.0e-6
    assert np.min(delta) > -1.0e-6
    return np.maximum(0.0, delta[:, -1, :])


def room(g, cycles, x, a, rank, valid, day, cap):
    st = cycles[:, 0] + day
    lo, hi = x[:, 1].min() + 60.0, x[:, 5].max() - 60.0
    mask = valid & (x[:, 0] == rank)
    t0 = a[mask, 5]
    first = x[mask, 5]
    enter = st[1:][(cycles[:-1, 3] > cycles[:-1, 2]) & (cycles[:-1, 1] < 50)]
    edge = np.r_[enter, np.inf][np.searchsorted(enter, t0)]
    cut = np.minimum(first, edge)
    knots = np.unique(
        np.concatenate(
            (
                [lo, hi],
                st,
                t0,
                cut,
                first,
                *(q[:, 0] + s for q in g for s in (-0.5, 0.0, 0.5)),
            )
        )
    )
    knots = knots[(knots >= lo) & (knots <= hi)]
    dt = np.diff(knots)
    t = knots[:-1] + dt * 0.5
    _, _, ok, pair = weights(g, t, 0.5, cap)
    j = np.searchsorted(st, t, side="right") - 1
    avail = (cap - np.maximum(cycles[j, 2], cycles[j, 3])) * (cycles[j, 1] <= 50)
    spare = np.minimum(avail, pair[rank]) * ok
    held = cover(t0, cut, t)
    free = np.maximum(0.0, spare - held)

    # Report all direct row seconds, capping overlaps at the local deficit.
    def mass(edge, shift):
        assert np.all(shift >= 0)
        start = edge - shift
        keep = (start < hi) & (edge > lo) & (shift > 1e-9)
        left = start[keep]
        grid = np.unique(np.r_[knots, left[(left > lo) & (left < hi)]])
        tick = grid[:-1] + np.diff(grid) * 0.5
        need = cover(left, edge[keep], tick)
        count = free[np.searchsorted(knots, tick, side="right") - 1]
        return float(np.diff(grid) @ np.minimum(count, need))

    def evaluate(shift):
        return np.array([mass(end, shift) for end in (t0, cut, first)])

    return mask, float(dt @ spare), float(dt @ free), evaluate


def model(name, ext, mass, clk, rows, extra):
    d = np.load(ext / "strict" / (name + ".ext.npz"))
    x, a = d["x"], d["ages"]
    g = [d["q0"], d["q1"]]
    (cap,) = {int(q[:, 1].max()) for q in g}
    valid = np.load(mass / (name + ".edge.mass.npz"))["valid"]
    v = np.load(ext / (name + ".stages.npz"))["v"]
    r = np.load(rows / (name + ".rows.npz"))
    day = int(x[0, 1] // 86400) * 86400
    ok, boot, *_ = events(v, x, a, r, valid, day)
    first = a[valid, 0].astype(int)
    finish = a[valid, 1].astype(int)
    sub = x[valid]
    booted = sub[:, 3] - day
    plan = {("original", 0): np.zeros(len(sub))}
    for trigger in ("exact", "route"):
        for size in (1, 2, 4, 8, len(x)):
            delta = np.zeros(len(sub))
            for rank in (0, 1):
                idx = sub[:, 0] == rank
                route, offer = sub[idx, 1:3].T
                begin = (
                    earlier(route, offer, g[rank], cap + extra, True)
                    if trigger == "exact"
                    else route
                )
                delta[idx] = advance(begin, offer, size)
            plan[trigger, size if size != len(x) else "all"] = delta
    delays = np.column_stack(list(plan.values()))
    proposed = np.full((len(v), len(plan)), -np.inf)
    np.maximum.at(proposed, first, booted[:, None] - delays)
    proposed[~ok] = boot[~ok, None]
    np.testing.assert_equal(proposed[:, 0], boot)
    assert np.all(proposed <= boot[:, None] + 1e-7)
    pressure = np.isfinite(boot) & ok
    selected = (proposed[pressure] < boot[pressure, None] - 0.001).sum(axis=0)
    rooms = [
        room(
            g,
            np.load(clk / (name + "." + tag + ".cycle86.npy")),
            x,
            a,
            k,
            valid,
            day,
            cap,
        )
        for k, tag in enumerate(("decode", "decode2"))
    ]
    for limit in (12, 13, 16):
        change = ends(v, boot, proposed, limit)
        assert np.all(change >= change[:, 0, None] - 1e-6)
        moved = change[finish]
        assert np.all(a[valid, 5, None] - moved >= sub[:, 3, None] - delays - 1e-5)
        effect = np.zeros((len(plan), 3))
        for mask, _, _, measure in rooms:
            by_side = moved[mask[valid]]
            for j in range(len(plan)):
                effect[j] += measure(by_side[:, j])
        for j, (trigger, slots) in enumerate(plan):
            yield dict(
                run=name,
                width=limit,
                trigger=trigger,
                slots=slots,
                cap=cap,
                extra=extra,
                requests=len(first),
                affected_offers=int((delays[:, j] > 0.001).sum()),
                offer_advance_s=delays[:, j].sum(),
                known_batches=int(ok.sum()),
                boot_shifted=int(selected[j]),
                changed_finishes=int((moved[:, j] - moved[:, 0] > 0.001).sum()),
                earlier_s=np.sum(moved[:, j] - moved[:, 0]),
                earlier_p99_s=np.quantile(moved[:, j] - moved[:, 0], 0.99),
                vacant_row_s=sum(r[1] for r in rooms),
                uncovered_row_s=sum(r[2] for r in rooms),
                pp7_row_s=effect[j, 0],
                next_row_s=effect[j, 1],
                client_row_s=effect[j, 2],
                incremental_pp7=effect[j, 0] - effect[0, 0],
                incremental_next=effect[j, 1] - effect[0, 1],
                incremental_client=effect[j, 2] - effect[0, 2],
            )


if __name__ == "__main__":
    paths = list(map(Path, sys.argv[1:5]))
    writer = None
    for item in sys.argv[5:]:
        n, k = item.split("=")
        for row in model(n, *paths, int(k)):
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
