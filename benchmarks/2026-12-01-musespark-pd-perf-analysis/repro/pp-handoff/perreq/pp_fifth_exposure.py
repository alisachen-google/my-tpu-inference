"""Align stable cycles, verified device caps and user streaming intervals.

CPU-only. Requires the per-request sidecars and the derived cycle86 and
stable30 arrays. The last start below is a client first-token timestamp,
not a queue entry or an observation of device scheduling order.
"""

import sys
from pathlib import Path
import numpy as np
from stable30 import routed, boundaries
from target_mix import p90


def onsets(turns, zero, rows):
    """Recover a constant client active set for each matched device cycle."""
    live = [q for q in turns if q.generation > 0]
    starts = np.rint(1e6 * np.array([q.start + q.ttft - zero for q in live])).astype(
        "i8"
    )
    ends = np.rint(1e6 * np.array([q.end - zero for q in live])).astype("i8")
    prompts = np.array([q.prompt for q in live])
    delta = np.lexsort((starts, ends))
    assert np.all(np.diff(starts) >= 0) and np.all(ends >= starts)
    a = np.rint(rows[:, 1] * 1e6).astype("i8")
    b = a + np.rint(rows[:, 4] * 1e3).astype("i8")
    assert (b > a).all() and (a[1:] >= b[:-1]).all()
    groups = (
        np.flatnonzero(
            np.diff(np.searchsorted(starts, a, side="right"))
            | np.diff(np.searchsorted(ends[delta], a, side="right"))
        )
        + 1
    )
    head = np.r_[0, groups]
    ints = np.diff(np.r_[head, len(rows)])
    subset = set()
    latest = []
    longest = []
    tie = []
    entry = []
    lo = hi = 0
    for idx in head:
        while lo < len(live) and starts[lo] <= a[idx]:
            subset.add(lo)
            lo += 1
        while hi < len(live) and ends[delta[hi]] <= a[idx]:
            subset.remove(delta[hi])
            hi += 1
        assert (
            len(subset) == rows[idx, 2]
            and sum(prompts[z] for z in subset) == rows[idx, 3]
        )
        last = max(subset)
        latest.append(prompts[last])
        longest.append(max(prompts[z] for z in subset))
        tie.append(sum(starts[x] == starts[last] for x in subset) > 1)
        entry.append(last)
    tt, st = boundaries(turns, zero)
    before = np.searchsorted(tt, a, side="right") - 1
    assert np.array_equal(
        before, np.searchsorted(tt, b, side="right") - 1
    ) and np.array_equal(st[before], rows[:, 2:4])
    return (
        live,
        starts,
        ends,
        a,
        b,
        np.repeat(latest, ints),
        np.repeat(longest, ints),
        np.repeat(tie, ints),
        np.repeat(entry, ints),
    )


def overlap(left, right, starts, ends):
    counts = np.r_[0, np.cumsum(right - left)]

    def at(t):
        i = np.searchsorted(right, t, side="right")
        return counts[i] + np.maximum(0, t - np.r_[left, np.iinfo(np.int64).max][i])

    return at(ends) - at(starts)


def analyze(groups, zero, rows, cycles, cap, al):
    results = []
    stats = {}
    for rank, turns in sorted(groups.items()):
        z = rows[rows[:, 0] == rank]
        live, a, b, left, right, x, mx, ties, last = onsets(turns, zero, z)
        raw = cycles[rank]
        raw = raw[raw[:, 1] <= 100]
        t0 = np.rint(raw[:, 0] * 1e6).astype("i8")
        t1 = t0 + np.rint(raw[:, 1] * 1e3).astype("i8")
        assert np.all(t0[1:] >= t1[:-1]) and np.all(t1 > t0)
        idx = np.searchsorted(t0, left)
        assert np.array_equal(t0[idx], left) and np.array_equal(t1[idx], right)
        assert np.array_equal(raw[idx, 2], z[:, 2])
        sl = b - a
        keep = sl > 0
        base = np.maximum(sl, 1)
        rated = np.array([q.rate for q in live])
        out = np.array([q.output for q in live])
        prompts = np.array([q.prompt for q in live])
        n = np.searchsorted(t0, b) - np.searchsorted(t0, a)
        cov = overlap(t0, t1, a, b) / base
        valid = keep & (rated > 0) & (out >= 128) & (cov >= 0.95)
        valid &= (np.abs(n * al / np.maximum(out - 1, 1) - 1) <= 0.05) & (
            np.abs(rated * base / 1e6 / np.maximum(out - 1, 1) - 1) < 0.01
        )
        full = raw[:, 2] == cap
        onfull = overlap(t0[full], t1[full], a, b) / base
        work = np.where(full, np.rint(raw[:, 4] * 1e3).astype("i8"), 0)
        assert np.all((work >= 0) & (work <= t1 - t0))
        on_target = overlap(t0, t0 + work, a, b) / base
        stable = overlap(left, right, a, b) / base
        sel = z[:, 2] == cap

        def when(t):
            good = sel & t
            return overlap(left[good], right[good], a, b) / base

        recent = (
            np.bincount(last[sel], weights=(right - left)[sel], minlength=len(live))
            / base
        )
        over = when(x >= 131072)
        direct = (
            np.bincount(
                last[sel & (x >= 131072)],
                weights=(right - left)[sel & (x >= 131072)],
                minlength=len(live),
            )
            / base
        )
        active = when(np.ones(len(x), bool))
        assert (
            np.all(active <= onfull + 1e-6)
            and np.all(recent <= active + 1e-6)
            and np.all(direct <= over + 1e-6)
        )
        data = dict(
            rate=rated,
            prompt=prompts,
            out=out,
            ok=valid,
            coverage=cov,
            full=onfull,
            target=on_target,
            stable=stable,
            stable_full=active,
            latest=recent,
            last_long=over,
            other_last_long=over - direct,
            own_last_long=direct,
            any_long=when(mx >= 131072),
            other_last_short=active - recent - (over - direct),
            total512=when(z[:, 3] >= 524288),
            total768=when(z[:, 3] >= 786432),
            total1024=when(z[:, 3] >= 1048576),
            latest_is_max=when(x == mx),
        )
        results.append(data)
        if ties.sum():
            raise ValueError("ambiguous last start")
        stats[rank] = (len(left), int(valid.sum()), int((rated > 0).sum()))
    return {k: np.concatenate([w[k] for w in results]) for k in results[0]}, stats


def main():
    routes, stable, clocks, output = map(Path, sys.argv[1:5])
    for name in sys.argv[5:]:
        groups, zero = routed(name, routes, timed_routes=True)
        rows = np.load(stable / (name + ".stable.npy"), allow_pickle=False)
        cycles = {
            rank: np.load(
                clocks
                / (
                    name
                    + (".decode" if rank == 0 else f".decode{rank + 1}")
                    + ".cycle86.npy"
                ),
                allow_pickle=False,
            )
            for rank in groups
        }
        cap = int(max(rows[:, 2]))
        observed = p90([q for g in groups.values() for q in g])
        data, stats = analyze(groups, zero, rows, cycles, cap, 4.05)
        print(name, cap, observed, stats)
        np.savez(output / (name + ".exposure.npz"), **data)
        for label, filt in [
            ("all", np.ones(len(data["ok"]), bool)),
            ("slow", data["rate"] <= observed),
            ("core", np.abs(data["rate"] / observed - 1) <= 0.03),
        ]:
            mask = data["ok"] & filt
            print(
                label,
                int(mask.sum()),
                " ".join(
                    k + "=%.3f" % np.mean(z[mask]) for k, z in data.items() if k != "ok"
                ),
            )


if __name__ == "__main__":
    main()
