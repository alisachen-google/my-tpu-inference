"""Accounting checks for the fixed-window sensitivity study."""

import numpy as np
import pytest
from pp_global_sensitivity import inside, amount_at, work, calibration
from pp_global_span import counted


def test_rounds_across_boundaries():
    values = [0, 1, 1024, 1025, 14336, 14337, 15360, 15361, 32768, 150000, 1048576]
    assert (work(values) == [12 * counted([v])[1] for v in values]).all()
    assert work(values).sum() * 1024 <= sum(values)
    with pytest.raises(ValueError):
        work([-1])


def test_inside_whole_cycles_no_fractional_credit():
    left = np.array([3, 5, 8])
    right = np.array([5, 6, 13])
    values = np.array([7, 11, 13])
    starts = np.array([0, 4, 3, 6, 5, 7, 10, 3])
    ends = np.array([2, 6, 5, 13, 13, 11, 12, 13])
    actual = inside(left, right, starts, ends, values)
    assert actual.tolist() == [0, 11, 7, 13, 24, 0, 0, 31]
    with pytest.raises(ValueError):
        inside(left, np.array([6, 7, 9]), starts, ends, values)


def test_interval_randomized_against_direct_summation():
    r = np.random.default_rng(103)
    t = r.choice(1400, 240, replace=False)
    t.sort()
    a, b = t[::2], t[1::2]
    v = r.uniform(0, 50, size=len(a))
    x = r.integers(0, 1450, size=311)
    y = x + r.integers(0, 400, size=311)
    np.testing.assert_allclose(
        inside(a, b, x, y, v), [v[(a >= i) & (b <= j)].sum() for i, j in zip(x, y)]
    )
    got = amount_at(a, v, x) - amount_at(b, v, x)
    np.testing.assert_allclose(got, [v[(a <= i) & (b > i)].sum() for i in x], atol=1e-9)


def test_two_decoders_are_held_out():
    z = np.zeros((1600, 10))
    z[800:, 0] = 1
    z[:, 2] = 4
    z[:, 3] = np.repeat([100000, 200000, 300000, 400000] * 2, 200)
    z[:, 4] = 1
    z[:, 5] = 7 + 2.8 * z[:, 3] / 1e6 + z[:, 0] * 0.125
    stats = calibration(z, 4)
    assert len(stats) == 2 and all(r["n"] == 800 for r in stats)
    assert stats[0]["base_ms"] == pytest.approx(7.125)
    assert stats[1]["base_ms"] == pytest.approx(7)
    for row in stats:
        assert row["ms_per_million"] == pytest.approx(2.8)
        assert row["mae50_ms"] == pytest.approx(0.125)


def test_joint_complete_turns():
    x = np.arange(0, 200000, 257)
    x = np.r_[x, [0, 8191, 8192, 8193, 16384, 16385, 24576, 24577, 1048576]]
    chunks = (x + 1023) // 1024
    expected = 8 * np.maximum((chunks + 7) // 8 - 2, 0)
    np.testing.assert_array_equal(work(x, joint=True), expected)
    assert np.all(expected * 1024 <= x)
