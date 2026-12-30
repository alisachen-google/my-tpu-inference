"""Check clock boundaries, conservation and aggregate-only client grouping."""

import numpy as np
import pytest
from traffic_windows30 import exposure, stage_means, partition


def samples():
    a = np.zeros((3, 25), float)
    a[:, 0] = [0, 1, 3]
    a[:, 1] = [0.25, 0.5, 1]
    a[:, 7] = [1, 2, 6]
    a[:, 16] = [2, 3, 7]
    return a


def test_boundary_and_missing_seconds():
    v = stage_means(samples(), 0.75, 3.5)
    assert v["sampled_s"] == 1.75
    assert v["p_busy"] == pytest.approx((0.25 * 0.25 + 0.5 + 0.5) / 1.75)
    assert v["d_running"] == pytest.approx((1.5 * 0.25 + 2.5 + 6.5 * 0.5) / 1.75)
    assert stage_means(samples(), 2, 3) == dict(sampled_s=0)


def test_duplicate_seconds_are_rejected():
    a = samples()
    a[1, 0] = a[0, 0]
    with pytest.raises(AssertionError):
        stage_means(a, 0, 3)


def test_split_conservation():
    a = samples()
    t = np.array(
        [
            [0.0, 1.0, 50.0, 3.0, 20.0, 0.02, 100.0, 0],
            [1.0, 3.0, 60.0, 5.0, 30.0, 0.04, 200.0, 0],
            [2.0, 3.5, 70.0, 7.0, 40.0, 0.1, 0.0, 0],
        ]
    )
    g = np.array([1, 0, -1])
    c = np.array([[0, 20, 0, 0, 0, 0, 0, 20, 0], [1, 30, 1, 30, 0, 0, 0, 0, 0]], float)
    x, y, z = [
        partition(t, g, c, a, 12, lo, hi) for lo, hi in [(0, 1), (1, 3.5), (0, 3.5)]
    ]
    assert x["count"] == x["completed"] == 1 and x["indexed"] == 1
    assert x["speed"] == 100 and x["old_fresh"] == x["evicted"] == 20
    assert y["speed"] == 200 and y["fresh"] == 70 and y["indexed_fresh"] == 30
    assert z["speed"] == pytest.approx(110) and z["missing_prior"] == 40
    for k in ("concurrent", "tpc", "opc"):
        assert x[k] + 2.5 * y[k] == pytest.approx(3.5 * z[k])
    for k in ("old_count", "indexed", "indexed_fresh", "completed", "fresh", "count"):
        assert x[k] + y[k] == z[k]


def test_zero_overlap():
    assert np.array_equal(
        exposure(np.array([0.0, 2.0]), np.array([1.0, 3.0]), 1, 2), [0.0, 0.0]
    )
