"""Cross-check stream membership, program filters and the decode-only screen."""

from collections import Counter
from contextlib import redirect_stdout
import io
import math

import numpy as np

from satmodel30 import fit, holdout, saturated
from stable30 import boundaries, exclude, programs, strength
from target_mix import Turn


def test_boundaries():
    rng = np.random.default_rng(76)
    start = 20 * 86400
    for n in range(1, 101):
        rows = []
        for _ in range(n):
            a, b = sorted(rng.integers(0, 12, size=2))
            rows.append(
                Turn(
                    start + a, start + b + 1, int(rng.integers(1, 1000)), 2, 0, 1, 1, 1
                )
            )
        if not any(t.generation > 0 for t in rows):
            continue
        ts, state = boundaries(rows, start)
        for point in np.arange(-1, 15, 0.5):
            index = np.searchsorted(ts, point * 1e6, side="right") - 1
            valid = [r for r in rows if r.start + r.ttft <= start + point < r.end]
            assert tuple(state[index]) == (len(valid), sum(r.prompt for r in valid))


def test_program_votes():
    keys = np.repeat([3, 5, 7, 9, 9, 9, 11], 40)
    secs = np.arange(len(keys)) // 40
    logs = {i: [i, i] for i in range(7)}
    keys[41] = 4
    logs[2].append(3)
    logs[3].pop()
    assert strength(keys[:-1], secs[:-1], logs) == {
        3: Counter({0: 1}),
        9: Counter({4: 1, 5: 1}),
    }
    stream = np.repeat([5] * 5 + [7] * 6 + [9] * 4, 40)
    tr = np.zeros((len(stream), 8, 4), dtype=np.int64)
    tr[:, 0, 3] = (np.arange(len(stream)) + 40) * 25000
    lines = []
    for i, rows in enumerate([2] * 5 + [3] * 5 + [4] + [4] * 4, start=1):
        lines.extend([f"12:00:{i:02} TP1 Decode batch, #running-req: 8"] * 3)
        lines.extend([f"00:00:{i:02} TP0 PID1] Decode batch, #running-req: {rows}"] * 2)
    with redirect_stdout(io.StringIO()):
        assert programs(stream, tr, lines) == {5: 2}


def slow_fifo(rows, curves, cap, floor, limit, charge, al):
    # One output token per tick. No event skipping.
    todo = list(rows)
    active = []
    rates = []
    elapsed = area = unsupported = 0.0
    while active or todo:
        while todo and len(active) < cap:
            length = sum(r.prompt for r, _, _ in active) + todo[0].prompt
            required = length + charge * (len(active) + 1)
            if limit and required > limit and len(active) >= floor:
                break
            active.append([todo.pop(0), elapsed, 0])
        n = len(active)
        size = sum(r.prompt for r, _, _ in active) / 1e6
        base, slope, lo, hi = curves[n]
        tick = (base + size * slope) / (al * 1000)
        area += n * tick
        elapsed += tick
        if size < lo or size > hi:
            unsupported += tick
        keep = []
        for t, start, done in active:
            if done + 1 < max(1, t.output - 1):
                keep.append([t, start, done + 1])
            elif t.rate > 0:
                rates.append((done + 1) / (elapsed - start))
        active = keep
    return rates, elapsed, area, unsupported


def test_fifo():
    rng = np.random.default_rng(513)
    curves = {k: (6 + k * 0.5, 2 + k * 0.05, 0.2, 0.85) for k in range(1, 7)}
    for _ in range(500):
        cap = int(rng.integers(1, 7))
        floor = int(rng.integers(1, cap + 1))
        charge = int(rng.integers(0, 5)) * 65536
        limit = int(rng.integers(0, 16)) * 131072
        rows = [
            Turn(0, 1, int(p) * 65536, int(o), 0, 0, int(o > 1), 1)
            for p, o in rng.integers(1, 11, size=(rng.integers(1, 70), 2))
        ]
        params = rows, curves, cap, floor, limit, charge, 4.05
        ref, *expected = slow_fifo(*params)
        rates, *actual = saturated(*params)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(rates, ref, rtol=1e-11)


def test_fit():
    data = np.array(
        [
            [w, 0, r, p, r + 1 + 5 * p / 1e6]
            for w in [0, 1]
            for r in [1, 2]
            for p in [150000, 300000, 460000, 550000]
        ]
    ).repeat(410, axis=0)
    for r, (base, slope, lo, hi) in fit(data, 2).items():
        assert math.isclose(base, r + 1) and math.isclose(slope, 5)
        assert lo == 0.15 and hi == 0.55
        for _, kept, total, bins, group, step, bias in holdout(data, r):
            assert kept == total == 1640 and bins == 4
            assert max(group, step, abs(bias)) < 1e-10
    failed = data.copy()
    failed[:, 4] = 20 - data[:, 4]
    for bad in (failed, data[:500]):
        try:
            fit(bad, 1)
        except ValueError:
            continue
        raise AssertionError("unsupported model accepted")


def test_ambiguous_intervals():
    rng = np.random.default_rng(29)
    for n in (0, 1, 6, 25, 75):
        start = rng.uniform(1, 30, size=n)
        periods = list(zip(start, start + rng.uniform(0, 2, size=n)))
        rows = np.zeros((500, 4))
        rows[:, 0] = rng.uniform(0, 35, size=len(rows))
        rows[:, 3] = rng.uniform(1, 15, size=len(rows))
        for guard in (0, 10, 100):
            valid = [
                r
                for r in rows
                if not any(
                    a <= r[0] + (r[3] + guard) / 1e3 and b >= r[0] - guard / 1e3
                    for a, b in periods
                )
            ]
            np.testing.assert_array_equal(
                exclude(rows, periods, guard), np.array(valid).reshape((-1, 4))
            )
    rows = np.array([[1.0, 0, 0, 10], [2.0, 0, 0, 1], [10.0, 0, 0, 1]])
    np.testing.assert_array_equal(exclude(rows, [(1.01, 2)], 0), rows[2:])


if __name__ == "__main__":
    test_ambiguous_intervals()
    test_boundaries()
    test_program_votes()
    test_fit()
    test_fifo()
    print("Membership, program votes, curve fitting and 500 FIFO comparisons passed")
