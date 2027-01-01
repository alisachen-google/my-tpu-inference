"""Decompose spare D row-time during observed P forwards.

Split each row at its final P launch. Walk the last chunk across all stages.
Before the last launch, do not assume an uninterrupted or single request.
For overlapping requests, also report the result of giving each group
precedence or assigning an even share to each observed candidate.
"""

import numpy as np
import csv
import sys
from pathlib import Path
from pp_result_wait import weights
from pp_prefill_demand import cover


def integrate(intervals, t, rates):
    area = np.r_[0, np.cumsum(np.diff(t) * rates)]

    def phi(x):
        return np.interp(x, t, area)

    return {k: phi(stop) - phi(start) for k, (start, stop) in intervals.items()}


def breakdown(v, first, last, launch):
    host, start, done, previous = np.moveaxis(v[last], -1, 0)
    ready = np.column_stack((launch, done[:, :-1]))
    eligible = np.maximum(previous, ready)
    posted = np.maximum(eligible, host)
    assert (
        np.all(eligible >= ready) and np.all(start >= posted) and np.all(done >= start)
    )
    assert np.all(first <= launch)
    parts = {"earlier": (first, launch)}
    for name, u, w in (
        ("busy", ready, eligible),
        ("issue", eligible, posted),
        ("gap", posted, start),
        ("compute", start, done),
    ):
        for stage in range(8):
            parts[name + str(stage)] = u[:, stage], w[:, stage]
    assert np.allclose(
        sum(stop - begin for begin, stop in parts.values()),
        done[:, 7] - first,
        atol=1e-6,
        rtol=0,
    )
    return parts


def replay(n, z, v, cycles, strict, age=0.5, trim=60, detail=None):
    x, a = z["x"], z["ages"]
    g = [z["q0"], z["q1"]]
    (cap,) = {int(v[:, 1].max()) for v in g}
    day = int(x[0, 1] // 86400) * 86400
    first = a[:, 2]
    last = a[:, 5]
    ft = x[:, 5]
    known = (
        (a[:, 0] >= 0) & (x[:, 3] <= first) & (first <= last) & (last <= ft) & strict
    )
    lo, hi = x[:, 1].min() + trim, ft.max() - trim
    v = v + day
    for rank, c in enumerate(cycles):
        st = c[:, 0] + day
        assert (
            st[0] < lo < hi < st[-1]
            and np.max(np.abs(np.diff(st) - c[:-1, 1] / 1000)) < 1e-6
        )
        assert np.array_equal(c[:-1, 3], c[1:, 2]) and c[:, 2].max() == cap
        m = known & (x[:, 0] == rank)
        ii, jj = a[m, 0].astype(int), a[m, 1].astype(int)
        assert np.max(np.abs(v[jj, 7, 2] - last[m])) < 1e-6
        assert np.max(np.abs(v[ii, 0, 0] - first[m])) < 1e-6
        begins, final = v[ii, 0, 0], v[jj, 7, 2]
        cut = v[jj, 0, 0]
        spans = breakdown(v, begins, jj, cut)
        enter = st[1:][(c[:-1, 3] > c[:-1, 2]) & (c[:-1, 1] < 50)]
        edge = np.r_[enter, np.inf][np.searchsorted(enter, final)]
        clipped = np.minimum(ft[m], edge)
        times = np.unique(
            np.concatenate(
                (
                    [lo, hi],
                    begins,
                    final,
                    ft[m],
                    st,
                    clipped,
                    *(val[:, 0] + off for val in g for off in (-age, 0.0, age)),
                )
            )
        )
        times = times[(times >= lo) & (times <= hi)]
        dt = np.diff(times)
        t = times[:-1] + dt * 0.5
        valid, under, both, pair = weights(g, t, age, cap)
        idx = np.searchsorted(st, t, side="right") - 1
        spare = (cap - np.maximum(c[idx, 2], c[idx, 3])) * (c[idx, 1] <= 50)
        host = under[rank] * valid
        dual = np.minimum(host, spare)
        bracket = np.minimum(pair[rank] * both, spare)
        active = cover(begins, final, t)
        full = cover(final, ft[m], t)
        short = cover(final, clipped, t)
        for mode, room, after in (
            ("host", host, full),
            ("both", dual, full),
            ("edge", dual, short),
            ("bracket", bracket, short),
            ("first", dual, np.zeros_like(full)),
        ):
            held = np.minimum(room, after)
            claim = np.minimum(room - held, active)
            scale = claim / np.maximum(active, 1)
            duration = integrate(spans, times, scale)
            weight = sum(duration.values())
            if detail is not None:
                detail(n, mode, rank, m, duration)

            def mass(z):
                return round(float(dt @ z), 6)

            assert abs(mass(claim) - weight.sum()) < 1e-5
            d = dict(
                run=n,
                rank=rank,
                cap=cap,
                n=len(ii),
                mode=mode,
                empty=mass(room),
                after=mass(held),
                active=mass(claim),
                left=mass(room - held - claim),
                earlier=float(duration["earlier"].sum()),
            )
            for key in ("busy", "issue", "gap", "compute"):
                for stage in range(8):
                    d[key + str(stage)] = float(duration[key + str(stage)].sum())
                d[key] = sum(d[key + str(stage)] for stage in range(8))
            for name, pick in (
                ("single", ii == jj),
                ("many", ii != jj),
                ("short", x[m, 7] - x[m, 9] - x[m, 10] < 4096),
                ("ends", final - begins < 0.5),
            ):
                d[name] = float(weight[pick].sum())
                count = cover(begins[pick], final[pick], t)
                d[name + "_first"] = mass(np.minimum(count, room - held))
            yield {
                k: round(value, 6) if isinstance(value, float) else value
                for k, value in d.items()
            }


if __name__ == "__main__":
    base, tracks, device = map(Path, sys.argv[1:4])
    writer = None
    for n in sys.argv[4:]:
        z = dict(np.load(base / (n + ".ext.npz")))
        r = dict(np.load(tracks / (n + ".stages.npz")))
        cycles = [
            np.load(device / (n + "." + label + ".cycle86.npy"))
            for label in ("decode", "decode2")
        ]
        for verify in (False, True):
            sel = (r["o"][:, 2] == 1) if verify else True
            for q in replay(n, z, r["v"], cycles, sel):
                row = dict(terminal=int(verify), **q)
                if writer is None:
                    writer = csv.DictWriter(
                        sys.stdout, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
