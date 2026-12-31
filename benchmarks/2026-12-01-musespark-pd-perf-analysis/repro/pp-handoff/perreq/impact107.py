"""Apply CPU differences once per visible host gap and preserve regressions."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from phase_tail30 import cumulative
from project105 import fixed, replay_savings
from stream_visibility68 import p90, read


def sensitivity(rows, near, rates, delta, cap=150):
    keys = near[:, 1] * 1e8 + near[:, 2]
    by = np.argsort(keys)
    groups = np.split(by, np.flatnonzero(np.diff(keys[by])) + 1)
    budget = [[], []]
    for ix in groups:
        pack = near[ix]
        _, rank, _, _, age, _, gap, cover, _, _, ms, _, _, _, _, stamp, *_ = pack[0]
        if ms > cap:
            continue
        end = stamp + (cover - age) * 0.001
        visible = min(1e3 * (pack[:, 15].max() - end), gap, pack[0, 8] - cover)
        if visible <= 0:
            continue
        savings = delta[pack[:, 0].astype(int)].sum()
        h = min(visible, abs(savings))
        if h > 0:
            budget[int(rank)].append((end, end + h * 0.001, np.sign(savings)))
    return compute(rows, rates, budget)


def compute(rows, rates, budget):
    rates = np.asarray(rates, dtype=float)
    baseline = p90(rates)
    left = Counter(x for x in rates if x > 0)
    points = []
    pos = neg = 0
    for d, intervals in enumerate(budget):
        y = rows[(rows[:, 3] == d) & (rows[:, 13] > 0)]
        rate = y[:, 13]
        span = (y[:, 12] - 1) / rate
        lo = y[:, 1]
        hi = lo + span
        good = (span > 0) & (np.abs(hi - y[:, 2]) < 0.01)
        delta = np.zeros(good.sum())
        if intervals:
            a, b, sign = np.array(sorted(intervals)).T
            assert (b > a).all() and (a[1:] >= b[:-1]).all()
            for v in [-1, 1]:
                mask = sign == v
                if not mask.any():
                    continue
                begin, end = a[mask], b[mask]
                delta += v * (
                    cumulative(begin, end, hi[good]) - cumulative(begin, end, lo[good])
                )
                if v == 1:
                    pos += sum(end - begin)
                else:
                    neg += sum(end - begin)
        ratio = delta / span[good]
        assert (ratio < 1).all()
        left.subtract(rate[good])
        points.extend(zip(rate[good], ratio))
    assert all(v >= 0 for v in left.values())
    points.extend((v, 0.0) for v in left.elements())
    shown, share = np.array(points).T
    assert abs(p90(shown) - baseline) < 1e-6
    return [
        sum(map(len, budget)),
        round(float(pos), 4),
        round(float(neg), 4),
        int(((shown < baseline) & (share > 0)).sum()),
        int(((shown < baseline) & (share < 0)).sum()),
        *(round(float(p90(shown / (1 - f * share))), 4) for f in [0, 0.5, 1]),
    ]


def run(a, name):
    rows = np.load(a.clock / (name + ".69.npz"))["rows"]
    table = np.load(a.offers / (name + ".near105.npy"))
    rates = np.asarray([x[2] for x in read(a.clients / (name + ".jsonl"))])
    y = np.load(a.data / (name + ".lengths107.npy"))
    durations = np.load(a.data / (name + ".speed107.npy"))
    assert np.array_equal(y[:, 0] >= 0, np.isfinite(durations).all(axis=(1, 2, 3)))
    delta = np.nan_to_num(
        -np.diff(np.median(durations[:, :, :, 0], axis=1), axis=1).ravel()
    )
    assert len(delta) == len(rows)
    print(name, "rows", len(rows), "queries", len(table), flush=True)
    for cutoff in [50, 150, 250]:
        full = sensitivity(rows, table, rates, delta, cutoff)
        if cutoff == 150:
            upper = fixed(rows, table, rates, delta, cutoff)
            print("positive only", upper[1][0])
        print("signed", cutoff, full, flush=True)
    if a.log and a.groups:
        slots = replay_savings(a.log, json.loads(a.groups.read_text()), rows)
        print(
            "slots/combined",
            sensitivity(rows, table, rates, slots),
            sensitivity(rows, table, rates, slots + delta),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["clients", "clock", "offers", "data"]:
        p.add_argument(k, type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--log", type=Path)
    p.add_argument("--groups", type=Path)
    a = p.parse_args()
    for n in a.names:
        run(a, n)
