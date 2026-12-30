"""Timing outcomes never influence selection between stable client episodes."""

import numpy as np
import pytest

from matched_runs30 import boundaries, distributions, match, summary
from target_mix import Turn


def turn(t, stop, n):
    return Turn(t, stop, n, 100, n, 1, 100, 1)


def test_windows():
    a = [turn(0, 3, 500), turn(4, 8, 100), turn(8, 20, 200), turn(10, 25, 500)]
    got = summary(a, 2, 10, 2, 2)
    np.testing.assert_allclose(got, [8, 2, 1, 50, 12.5, 1, 100, 100, 5 / 16])


def test_profiles():
    a = np.array([[0, 1, 1, 10], [0, 3, 2, 30], [0, 4, 1, 20]])
    rows = {0: [turn(0, 4, 10), turn(2, 7, 20)]}
    assert distributions(a, rows, 0) == {0: (10,), 1: (10, 20), 2: (20,)}
    a[0, 3] = 12
    with pytest.raises(AssertionError):
        distributions(a, rows, 0)


def test_constrained_pairing():
    a = np.array([[0, 10, 2, 100, 3], [1, 20, 2, 100, 4], [1, 25, 1, 100, 2]])
    b = np.array([[1, 16, 2, 100, 4], [0, 30, 2, 100, 2], [0, 41, 1, 100, 5]])
    x = {0: (40, 60), 1: (30, 70), 2: (100,)}
    y = {0: (39, 61), 1: (2, 98), 2: (100,)}

    def select(peak, worker=False):
        return list(
            match((a, b), (x, y), seconds=15, total=8, peak=peak, worker=worker)
        )

    assert select(10) == [(0, 0)]
    assert select(10, True) == [(1, 0)]
    assert select(None) == [(0, 0), (1, 1)]
    a[:, 4] = [99, 1, 4]
    b[:, 4] = [99, 2, 3]
    assert select(None) == [(0, 0), (1, 1)]


def test_separate_clocks_are_opt_in():
    a = [turn(10, 1000, 10)]
    b = [turn(4100, 5200, 20)]
    with pytest.raises(ValueError):
        boundaries([a, b], False)
    assert boundaries([a, b], True) == [(10, 1000), (4100, 5090)]
    assert boundaries([b, a], True) == [(4100, 5090), (10, 1000)]


def test_concurrent_boundaries():
    a = [turn(10, 800, 10), turn(690, 1400, 20)]
    b = [turn(160, 1000, 20)]
    assert boundaries([a, b], False) == [(160, 1000)] * 2
    assert boundaries([a, b], True) == [(10, 850), (160, 1000)]
    with pytest.raises(ValueError):
        boundaries([a, [turn(170, 770, 1)]], True)
