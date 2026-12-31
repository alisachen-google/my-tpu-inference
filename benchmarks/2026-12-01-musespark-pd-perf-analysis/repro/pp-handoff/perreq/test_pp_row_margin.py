"""Unit tests for within-worker, fixed-membership changes."""

import numpy as np
import pytest

from pp_row_margin import changes, report


def sample():
    # 8 ms in each two-row step, 10 ms in each three-row step.
    times = np.array([1, 25000, 65000])
    states = np.array([[2, 100], [3, 200], [2, 100]])
    data = []
    for n, ms, start, rows, total in [
        (2, 8, 0.001, 2, 100),
        (3, 10, 0.030, 3, 200),
        (2, 8, 0.070, 2, 100),
    ]:
        for i in range(n):
            data.append([0, start + i * ms / 1000, rows, total, ms, ms - 2, 1, 1, 1, 1])
    return np.array(data), times, states


def test_join_with_short_middle_cannot_reuse_cycles():
    pairs = changes(*sample(), 2, 0.5)
    assert len(pairs) == 1
    r = report(pairs)[0]
    assert r["rows"] == 3 and r["extra_input"] == 100
    assert r["delta_ms"] == [2, 2, 0, 0]
    assert r["step_work_gain_pct"] == 20
    assert r["per_user_pct"] == -20


def test_departure_uses_the_same_orientation():
    data, t, s = sample()
    p = changes(data[2:], t, s, 2, 0.5)
    assert len(p) == 1 and p[0][1] == -1
    assert report(p)[0]["delta_ms"][0] == 2


def test_disjoint_samples_and_gap():
    d, t, s = sample()
    assert len(changes(d, t, s, 1, 0.5)) == 2
    assert not changes(d, t, s, 1, 0.005)
    assert not changes(d, t, s, 3, 0.5)


def test_net_one_but_membership_changed():
    d, t, s = sample()
    changes_at = np.array([1, 19000, 21000, 25000, 65000])
    states = np.array([[2, 100], [1, 50], [2, 150], [3, 200], [2, 100]])
    assert not changes(d[:5], changes_at, states, 2, 0.5)


def test_reject_cycle_crossing_client_change():
    d, t, s = sample()
    t[1] = 12000
    with pytest.raises(ValueError, match="live set"):
        changes(d, t, s, 2, 0.5)


@pytest.mark.parametrize(
    "field,value", [(0, 1), (1, 0), (2, 3), (3, 4), (4, 7), (5, np.nan)]
)
def test_inconsistent_clock_or_membership(field, value):
    d, t, s = sample()
    d[1, field] = value
    with pytest.raises(ValueError):
        changes(d, t, s, 2, 0.5)


def test_same_worker_and_same_program_for_each_window():
    d, t, s = sample()
    d[0, 8] = 99
    assert not changes(d[:5], t, s, 2, 0.5)
    d, t, s = sample()
    d[0, 1] -= 0.0001
    assert not changes(d[:5], t, s, 2, 0.5)
    assert report([]) == []
