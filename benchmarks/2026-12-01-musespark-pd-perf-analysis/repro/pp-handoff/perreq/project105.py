"""D-side offer gap matching and fixed-trajectory sensitivity.

The clock is a CRI observation of a log statement, not a CPU end event.
Do not estimate bandwidth or attribute the full host gap to allocation.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from link98 import align
from phase_tail30 import cumulative
from stream_visibility68 import p90, read


def projection(rate_table, all_rates, intervals):
    baseline = p90(all_rates)
    unused = Counter(q for q in all_rates if q > 0)
    sets = []
    seconds = 0
    for d in (0, 1):
        i = rate_table[(rate_table[:, 3] == d) & (rate_table[:, 13] > 0)]
        rate = i[:, 13]
        span = (i[:, 12] - 1) / rate
        lo = i[:, 1]
        hi = lo + span
        good = (span > 0) & (np.abs(hi - i[:, 2]) < 0.01)
        v = np.asarray(intervals[d], dtype=np.float64).reshape(-1, 2)
        if len(v):
            v = v[np.argsort(v[:, 0])]
            a, b = v.T
            assert (b > a).all() and (b[:-1] <= a[1:]).all()
            seconds += np.sum(b - a)
            saving = cumulative(a, b, hi[good]) - cumulative(a, b, lo[good])
        else:
            saving = np.zeros(good.sum())
        share = saving / span[good]
        assert np.all(share >= 0) and np.all(share < 1)
        unused.subtract(rate[good])
        sets.extend(zip(rate[good], share))
    assert all(v >= 0 for v in unused.values())
    sets.extend((x, 0.0) for x in unused.elements())
    rates, share = np.array(sets).T
    assert abs(p90(rates) - baseline) < 1e-6
    return [
        round(float(seconds), 4),
        int((share > 0).sum()),
        int(((rates < baseline) & (share > 0)).sum()),
        *(round(float(p90(rates / (1 - f * share))), 4) for f in [0, 0.5, 1]),
    ]


def fixed(rows, near, rates, savings, cap_ms=150, delta=0):
    # One time envelope per host cycle. Repeated offers in the same
    # interval share the gap. Deduplicate before projecting to streams.
    out = [[[], []] for _ in range(3)]
    counts = Counter()
    keys = near[:, 1] * 1e8 + near[:, 2]
    groups = np.split(np.argsort(keys), np.flatnonzero(np.diff(np.sort(keys))) + 1)
    for ix in groups:
        pack = near[ix]
        _, rank, _, _, age, _, gap, cover, _, _, ms, r, s, _, _, stamp, *_ = pack[0]
        if ms > cap_ms:
            continue
        peak = pack[:, 16].max()
        if peak < delta:
            continue
        end = stamp + (cover - age) * 0.001
        latest = pack[:, 15].max()
        before = min(1e3 * (latest - end), gap, pack[0, 8] - cover)
        if before <= 0 or gap <= 0:
            continue
        counts["cycles"] += 1
        counts["offers"] += len(pack)
        counts["same_rows"] += int(r == s)
        # Upper envelope on the logged side. A CPU replay difference
        # may overlap the old target or subsequent work on the device.
        saving = max(0, savings[pack[:, 0].astype(int)].sum())
        for mode, h in enumerate((min(before, saving), before, gap)):
            if h > 0:
                out[mode][int(rank)].append([end, end + h / 1000])
    return dict(counts), [projection(rows, rates, v) for v in out]


def replay_savings(log, groups, rows):
    samples = np.array(
        [
            list(map(int, l.split()[1:]))
            for l in log.read_text().splitlines()
            if l.startswith("timing ")
        ]
    )
    ii, rep, p, held, s, *_, f = samples.T
    n = sum(len(v[1]) for v in groups)
    assert sorted(zip(ii, rep)) == [(i, k) for i in range(n) for k in (0, 1)]
    pairs, dropped = align(rows, groups)
    assert dropped == 0
    source = np.array([i + d * len(groups[0][1]) for j, d, i in sorted(pairs)])
    assert np.array_equal(p[rep == 0][source], rows[:, 5])
    assert np.array_equal(held[rep == 0][source], rows[:, 9])
    return np.bincount(ii, weights=(s - f) * 1e-6)[source] / 2


def matched(
    a,
    horizon=180,
    min_recv=131072,
    control=4096,
    unit=65536,
    same=True,
    cohort=True,
    raw=False,
):
    # Nearest time within a fixed request-size bucket, current and next
    # batch sizes, decoder role and whether any remote offer was available.
    (
        ix,
        d,
        cy,
        n,
        age,
        lag,
        gap,
        cover,
        host,
        second,
        ms,
        r,
        s,
        main,
        draft,
        stamp,
        delta,
        p,
        miss,
        off,
    ) = a.T
    valid = (ms <= 150) & (n == 1) & (lag >= 0) & (age >= 0)
    if same:
        valid &= r == s
    match = valid & (delta < control)
    result = []
    for i in np.flatnonzero(valid & (delta >= min_recv)):
        take = (
            match
            & (d == d[i])
            & (r == r[i])
            & (s == s[i])
            & (np.abs(stamp - stamp[i]) <= horizon)
        )
        take &= p // unit == p[i] // unit
        if cohort:
            take &= (off > 0) == (off[i] > 0)
        sel = np.flatnonzero(take)
        if not sel.size:
            continue
        k = sel[np.argmin(np.abs(stamp[sel] - stamp[i]))]
        result.append((i, k))
        match[k] = False
    if not result:
        return []
    i, j = np.array(result).T
    assert len(set(i)) == len(i) == len(set(j))
    if raw:
        return i, j

    def med(v):
        return round(float(np.median(v)), 3)

    return [
        len(i),
        med(abs(p[i] - p[j])),
        med(abs(stamp[i] - stamp[j])),
        med(gap[i]),
        med(gap[j]),
        *(med(v[i] - v[j]) for v in (gap, age, lag, cover, main, draft)),
    ]


def run(a, name):
    rows = np.load(a.clock / (name + ".69.npz"))["rows"]
    table = np.load(a.folder / (name + ".near105.npy"))
    rates = np.asarray([x[2] for x in read(a.clients / (name + ".jsonl"))])
    print(
        name,
        "rows",
        len(rows),
        "pairs (N, |dP|, |dt|, gap large/small, diffs gap, age, lag, cover, target, draft)",
        flush=True,
    )
    for params in [
        {},
        {"same": False},
        {"same": False, "cohort": False},
        {"same": False, "horizon": 60},
        {"same": False, "horizon": 300},
        {"same": False, "unit": 32768},
    ]:
        print(params, matched(table, **params), flush=True)
    if a.log:
        savings = replay_savings(
            a.log, json.loads((a.groups / (name + ".d98")).read_bytes()), rows
        )
        for cutoff in [50, 150, 250]:
            for delta in [0, 65536, 131072] if cutoff == 150 else [0]:
                print(
                    "fixed",
                    cutoff,
                    delta,
                    *fixed(rows, table, rates, savings, cutoff, delta),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("clients", "clock", "folder"):
        parser.add_argument(k, type=Path)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--groups", type=Path)
    args = parser.parse_args()
    for name in args.names:
        run(args, name)
