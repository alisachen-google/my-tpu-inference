"""Conditional depth change on unchanged, ordered PP steps.

Reconstruct W=12 exactly. Vary only the return dependency. Freeze a new row
at bootstrap, unknown bundles at observed host time, and optionally large
PP0 residuals too. Count overlaps with measured D vacancies rather than
equating a hypothetical PP7 advance with an end-to-end gain.
"""

import csv
import sys
from pathlib import Path

import numpy as np
from pp_prefill_demand import cover
from pp_result_wait import weights


def events(v, x, a, r, valid, day):
    host, run, end, previous = v.transpose(2, 0, 1)
    assert np.max(abs(host[:, 0] - r["x"][:, 0])) < 1.0e-5
    # Count continuations by observed owner, never by the prompt length.
    seen = set()
    old = np.zeros(len(v), dtype=int)
    for i, p, s, k in sorted(r["owners"].astype(int).tolist()):
        if k != 0 and k in seen:
            old[i] += 1
        if k != 0:
            seen.add(k)
    boot = np.full(len(v), -np.inf)
    first = a[valid, 0].astype(int)
    assert np.max(abs(host[first, 0] + day - a[valid, 2])) < 1e-5
    assert (x[valid, 3] <= a[valid, 2] + 1e-5).all()
    np.maximum.at(boot, first, x[valid, 3] - day)
    count = np.bincount(first, minlength=len(v))
    ready = count + old == r["x"][:, 1]
    assert (count + old <= r["x"][:, 1]).all()
    boot[~ready] = host[~ready, 0]
    assert np.all(boot <= run[:, 0] + 1.0e-5)
    prev = np.maximum(previous[:, 0], boot)
    bound = prev.copy()
    bound[12:] = np.maximum(prev[12:], end[:-12, -1])
    assert np.min(run[12:, 0] - bound[12:]) >= -1.0e-5
    credit = np.maximum(0, bound - prev)
    offer = np.full(len(v), -np.inf)
    offer[12:] = end[:-12, -1]
    # Check whether the dispatch really comes after the result.
    return ready, boot, credit, run[:, 0] - bound, host[:, 0] - offer


def new_ends(v, boot, limit):
    host, run, done, prev = v.transpose(2, 0, 1)
    service = done - run
    base = np.column_stack((np.r_[prev[:12, 0], done[:-12, -1]], done[:, :-1]))
    base[:, 0] = np.maximum(base[:, 0], boot)
    gap = run - np.maximum(base, prev)
    assert gap[12:].min() >= -1.0e-5
    step = gap + service
    assert step[12:].min() > 0
    # Common boundary to all depths.
    k0 = 32
    change = step.copy()
    change[:k0] = done[:k0]
    for i in range(k0, len(change)):
        t = max(change[i - limit, -1], boot[i])
        for k in range(8):
            t = max(change[i - 1, k], t) + step[i, k]
            change[i, k] = t
    delta = done - change
    if limit == 12:
        assert np.abs(delta).max() < 1.0e-6
    if limit >= 12:
        assert delta.min() > -1.0e-6
    return np.maximum(delta, 0.0)


def vacancy(z, ss, cc, x, a, valid, day, cap, trim=60.0, age=0.5):
    g = [z["q0"], z["q1"]]
    lo = x[:, 1].min() + trim
    hi = x[:, 5].max() - trim
    for rank, c in enumerate(cc):
        st = c[:, 0] + day
        assert st[0] < lo < hi < st[-1] and c[:, 2].max() == cap
        ix = valid & (x[:, 0] == rank)
        end = a[ix, 1].astype(int)
        ft = x[ix, 5]
        t0 = a[ix, 5]
        assert np.all(ft >= t0)
        enter = st[1:][(c[:-1, 3] > c[:-1, 2]) & (c[:-1, 1] < 50)]
        edge = np.r_[enter, np.inf][np.searchsorted(enter, t0)]
        cut = np.minimum(ft, edge)
        knots = np.unique(
            np.concatenate(
                (
                    [lo, hi],
                    st,
                    t0,
                    cut,
                    *(q[:, 0] + s for q in g for s in (-age, 0.0, age)),
                )
            )
        )
        knots = knots[(knots >= lo) & (knots <= hi)]
        dt = np.diff(knots)
        t = knots[:-1] + dt * 0.5
        ok, under, both, pair = weights(g, t, age, cap)
        j = np.searchsorted(st, t, side="right") - 1
        spare = (cap - np.maximum(c[j, 2], c[j, 3])) * (c[j, 1] <= 50.0)
        held = cover(t0, cut, t)
        for name, observed in [
            ("prior", ok * under[rank]),
            ("bracket", both * pair[rank]),
        ]:
            empty = np.minimum(spare, observed)
            possible = np.maximum(0, empty - held)
            total = dt @ empty
            mass = dt @ possible
            # Sum the union with multiplicity capped at the local deficit.
            for key, change in ss.items():
                shift = change[end, -1]
                left = t0 - shift
                # A transfer still cannot finish before bootstrap.
                assert (left >= x[ix, 3] - 1.0e-5).all()
                valid_step = (t0 >= lo) & (t0 < hi)
                n = np.count_nonzero(valid_step)
                fg = shift[valid_step]
                result = dict(
                    rank=rank,
                    mode=name,
                    test=key,
                    total=total,
                    left=mass,
                    n=n,
                    shifted=(fg > 0.001).sum(),
                    advance=fg.sum(),
                    advance90=np.quantile(fg, 0.9),
                    advance99=np.quantile(fg, 0.99),
                )
                for hold in (0.0, 0.1, 0.3):
                    # Merge both original and hypothetical edges of each interval
                    # with the old gauge grid to avoid rounding at either end.
                    u = np.minimum(t0, left + hold)
                    grid = np.unique(np.r_[knots, u[(u > lo) & (u < hi)]])
                    tick = grid[:-1] + np.diff(grid) * 0.5
                    live = possible[np.searchsorted(knots, tick, side="right") - 1]
                    active = cover(u, t0, tick)
                    val = np.diff(grid) @ np.minimum(live, active)
                    result["row_ms%d" % int(hold * 1000)] = val
                yield result


def evaluate(name, source, rows, stages, mask, cycles):
    z = np.load(source / (name + ".ext.npz"))
    x = z["x"]
    a = z["ages"]
    day = int(x[0, 1] // 86400) * 86400
    r = np.load(rows / (name + ".rows.npz"))
    v = np.load(stages / (name + ".stages.npz"))["v"]
    valid = np.load(mask / (name + ".edge.mass.npz"))["valid"]
    (cap,) = {int(z[k][:, 1].max()) for k in ("q0", "q1")}
    ready, boot, credit, wait, issued = events(v, x, a, r, valid, day)
    cc = [
        np.load(cycles / (name + "." + key + ".cycle86.npy"))
        for key in ("decode", "decode2")
    ]
    lo = x[:, 1].min() - day + 60
    hi = x[:, 5].max() - day - 60
    s = (v[:, 0, 1] >= lo) & (v[:, 0, 1] < hi)
    full = (credit > 1.0e-6) & s
    before = v[12:, 0, 3]
    original = v[:-12, 7, 2] - before
    gross = np.maximum(original, 0.0)[s[12:]].sum()
    next_wall = (v[:-13, 7, 2] > v[13:, 0, 3])[s[13:]].sum()
    general = dict(
        gross=gross,
        next_wall=next_wall,
        run=name,
        cap=cap,
        steps=s.sum(),
        known=ready[s].sum(),
        full=full.sum(),
        gap=credit[s].sum(),
        late=credit[full & (issued > 0.02)].sum(),
        early=credit[full & (issued < -0.0001)].sum(),
        close=credit[full & (issued >= -0.0001) & (issued <= 0.02)].sum(),
        span=hi - lo,
    )
    ss = {}
    for tag, w in (
        ("base", 12),
        ("tight", 13),
        ("tight", 14),
        ("tight", 16),
        ("tight", 20),
        ("boot", 13),
        ("boot", 14),
        ("boot", 16),
        ("boot", 20),
    ):
        anchor = boot.copy()
        if tag == "tight":
            anchor[wait > 0.020] = v[wait > 0.020, 0, 0]
        ss[tag + str(w)] = new_ends(v, anchor, w)
    for item in vacancy(z, ss, cc, x, a, valid, day, cap):
        yield dict(**general, **item)


if __name__ == "__main__":
    writer = None
    for name in sys.argv[6:]:
        for row in evaluate(name, *map(Path, sys.argv[1:6])):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(
                {
                    k: val if isinstance(val, str) else round(val, 8)
                    for k, val in row.items()
                }
            )
