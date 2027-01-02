"""Which PP8 transitions can be changed at the preceding launch?

Only aggregate observations leave the private run directory. The second
batch's neighbors are held out until after a candidate has been chosen.
Elapsed times are model estimates for a single pair with all other clocks
fixed. Do not sum them to estimate end-to-end speed.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from pp7_neighbor_cost import critical, ends
from pp_pipeline_bubbles import contexts
from pp_share_padding import BUDGET, QUANTUM, ceil, fits, model, records, timing


def transition(name, batch, v, x, age, valid, mass):
    r = batch["x"]
    first, last = age[valid, :2].astype(int).T
    h, s, _, prev = v.transpose(2, 0, 1)
    boot = x[valid, 3] - int(x[0, 1] // 86400) * 86400
    assert np.all(boot <= h[first, 0] + 1e-5)
    waiting = mass["busy"][valid]
    dwell = np.bincount(last, weights=waiting, minlength=len(r))
    new = np.bincount(first, minlength=len(r))
    owners = [set() for _ in r]
    for k, _, _, key in batch["owners"]:
        # rowfit29 uses negative checkpoint IDs for shorter rows.
        if key != 0:
            owners[k].add(key)
    shared = np.array([bool(a & b) for a, b in zip([set()] + owners[:-1], owners)])
    delta = np.diff(contexts(batch), prepend=np.nan)
    known = np.isfinite(delta) & ((s[:, 0] - prev[:, 0]) <= 0.005)
    changed = known & (r[:, 9] != np.roll(r[:, 9], 1))
    short = (first == last) & (x[valid, 7] - x[valid, 9] - x[valid, 10] < 4096)
    for lead in [0, 20]:
        early = (first > 0) & (boot <= h[first - 1, 0] - lead / 1000)
        all_early = np.bincount(first, weights=early, minlength=len(r)) == r[:, 1]
        for key, mask in [
            ("cross_bucket", changed),
            ("context_fall", changed & (delta <= -131072)),
            ("all", known),
        ]:
            sample = mask[last] & short
            yield dict(
                name=name,
                group=key,
                lead_ms=lead,
                pairs=mask.sum(),
                overlap_s=dwell[mask].sum(),
                shared_s=dwell[mask & shared].sum(),
                all_new_s=dwell[mask & (new == r[:, 1])].sum(),
                all_early_s=dwell[mask & all_early].sum(),
                short_s=waiting[sample].sum(),
                short_early_s=waiting[sample & early].sum(),
                short_early_shared_s=waiting[sample & early & shared[last]].sum(),
            )


def choose(cost, start, q, tail, neighbors, first_cap):
    """Shift work toward a small last chunk without predicting its neighbors."""
    options = []
    for u in range(q, 0, -QUANTUM):
        end = q + tail - u
        if not fits_last(cost, start + u, end, [], BUDGET):
            continue
        if u != q and not fits(cost, start, u, neighbors, first_cap):
            continue
        options.append(
            (u, timing(cost, start, u, neighbors), timing(cost, start + u, end, []))
        )
    if not options or options[0][0] != q:
        return q
    _, a, b = options[0]
    return -min((max(t1, t2), -u) for u, t1, t2 in options if t1 + t2 <= a + b + 1e-4)[
        1
    ]


def fits_last(cost, start, last, others, limit):
    return (
        ceil(last) + sum(ceil(w) for _, w, _ in others) <= limit
        and cost.chunk(start, last, 0, 0.0, 0.0, limit, 0) >= last
        and fits(cost, start, last, others, limit)
    )


def balance(name, batch, v, x, age, valid):
    cost = model(batch)
    # Match the long-row screen in pp7_neighbor_cost (positive IDs).
    r, rows, blocks = records(batch)
    final, times = ends(rows, x, age, valid)
    samples = []
    for owner, seq in blocks.items():
        if owner not in final:
            continue
        begin, i = times[owner]
        if i <= begin or i not in seq or i - 1 not in seq:
            continue
        start, q = seq[i - 1]
        prior, tail = seq[i]
        assert start + q == prior and prior + tail == final[owner]
        if q < 2 * QUANTUM or q % QUANTUM:
            continue
        a = [row for row in rows[i - 1] if row[2] != owner]
        u = choose(cost, start, q, tail, a, r[i - 1, 9])
        if u == q:
            continue
        end = q + tail - u
        assert u * (2 * start + u) + end * (2 * (start + u) + end) == q * (
            2 * start + q
        ) + tail * (2 * prior + tail)
        b = [row for row in rows[i] if row[2] != owner]
        fit = fits_last(cost, start + u, end, b, BUDGET)
        same = fits_last(cost, start + u, end, b, r[i, 9])
        first = last = np.nan
        if fit:
            ratio1 = timing(cost, start, u, a) / timing(cost, start, q, a)
            ratio2 = timing(cost, start + u, end, b) / timing(cost, prior, tail, b)
            assert max(abs(t) for t in critical(v, i - 1, [1.0, 1.0])) < 1e-5
            first, last = critical(v, i - 1, [ratio1, ratio2])
        samples.append((not a, not b, fit, same, first, last))
    data = np.asarray(samples)
    for key, mask in [
        ("all", np.ones(len(samples), dtype=bool)),
        ("both_single", data[:, 0] * data[:, 1] > 0),
    ]:
        sub = data[mask]
        good = sub[sub[:, 2] > 0]
        yield dict(
            name=name,
            group=key,
            proposed=len(sub),
            feasible=len(good),
            within_next_bucket=int(sub[:, 3].sum()),
            mean_first_ms=good[:, 4].mean(),
            mean_finish_ms=good[:, 5].mean(),
            faster=(good[:, 5] < -1).sum(),
            slower=(good[:, 5] > 1).sum(),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["rows", "stages", "mass", "out"]:
        p.add_argument(arg, type=Path)
    p.add_argument("names", nargs="+")
    a = p.parse_args()
    tables = {"actions": [], "balance": []}
    for name in a.names:
        batch = dict(np.load(a.rows / (name + ".rows.npz")))
        track = np.load(a.stages / "strict" / (name + ".ext.npz"))
        mass = np.load(a.mass / (name + ".edge.mass.npz"))
        v = np.load(a.stages / (name + ".stages.npz"))["v"]
        args = name, batch, v, track["x"], track["ages"], mass["valid"]
        tables["actions"].extend(transition(*args, mass))
        tables["balance"].extend(balance(*args))
    for key, rows in tables.items():
        with (a.out / (key + ".csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
