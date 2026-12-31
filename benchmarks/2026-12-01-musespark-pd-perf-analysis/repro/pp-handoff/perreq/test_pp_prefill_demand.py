import numpy as np
import pytest
from pp_prefill_demand import cover, queue, analyze
from pp_signal import labels, scores, by_rank
from pp_admission_signal import opportunities, window


@pytest.fixture
def state():
    x = np.array(
        [
            [0, 0, 1, 2, 6, 8, 4, 200, 100, 0, 0, 0],
            [1, 1, 2, 3, 7, 9, 5, 300, 100, 0, 0, 0],
        ],
        float,
    )
    g = [
        np.array([[0, 1, 0, 1, 0, 0], [5, 2, 0, 0, 0, 0]], float),
        np.array([[0, 2, 0, 0, 1, 0], [5, 2, 0, 0, 0, 0]], float),
    ]
    return x, g


def test_left_open_sample_and_stale(state):
    _, g = state
    t = np.array([0, 1, 2, 5, 5.1, 7])
    ok, q = queue(g[0], t, 1)
    assert list(ok) == [False, True, False, False, True, False]
    assert list(q[0, ok]) == [1, 2]
    assert labels(g, 2, np.array([5, 5.01]), 10).tolist() == [1, 0]
    assert window(g[::-1], np.array([5]), 2, 10)[1][0] == -1


def test_halfopen_spans():
    t = np.arange(5)
    assert cover(np.array([1, 2]), np.array([3, 4]), t).tolist() == [0, 1, 2, 1, 0]
    with pytest.raises(ValueError):
        cover(np.array([2]), np.array([1]), t)


def test_sum_and_overlap(state):
    x, g = state
    a = analyze(x, g, 2, 10)
    assert a["possible"] == a["covered"] == 36
    assert a["no_ready"] == a["with_xfer"] == 5
    assert a["peer_ready"] == 2
    assert a["large_both"] == 1
    assert a["boot_to_checkpoint"] == 3
    assert a["both"] + a["only_after"] + a["only_before"] + a["neither"] == 5
    assert analyze(x, g, 2, 2)["covered"] == 16


def test_omit_unknown_peer_and_bad_capacity(state):
    x, g = state
    g[1][0, 0] = 1
    assert analyze(x, g, 2, 10)["covered"] == 32
    with pytest.raises(ValueError):
        analyze(x, g, 1, 10)
    with pytest.raises(ValueError):
        analyze(x, g, 2, 10, 5)
    x[0, 6] = 7
    with pytest.raises(ValueError):
        analyze(x, g, 2, 10)


def test_forecast_does_not_read_later_events(state):
    x, g = state
    t = np.array([2, 3, 3.5, 6, 6.5])
    assert by_rank(x, 4, t, 1).tolist() == [0, 0, 0, 0, 1]
    assert scores(x, t)["boot-unfinished"].tolist() == [0, 1, 0, 0, -1]
    assert scores(x[::-1], t)["boot-unfinished"].tolist() == [0, 1, 0, 0, -1]
    assert by_rank(x, 3, np.array([3, 3.01]), 1).tolist() == [1, -1]


def test_exclude_coissued_and_unobserved_choices(state):
    x, g = state
    assert len(opportunities(x, 0, 0.05)) == 1
    assert len(opportunities(x, 0, 1)) == 0
    x[1, 6] = x[1, 3]
    assert len(opportunities(x, 0, 0.05)) == 0


def test_strict_sample_needs_actual_work(state):
    x, g = state
    g[1][:, 4] = 0
    assert window(g, np.array([3]), 2, 10)[1][0] == 0
    assert window(g, np.array([3]), 2, 10, True)[1][0] == 1
    g[0][:, 3] = 0
    assert window(g, np.array([3]), 2, 10, True)[1][0] == 0


def test_bounded_decision_screen(state):
    from pp_service_replay import assess

    x, g = state
    assert list(assess(x, g)) == [0, 0, 0]
    with pytest.raises(ValueError):
        assess(x, g, stages=0)
    # At t=70 D0 leads in service. D1 has new bootstraps, with a
    # still-pending prompt. Two recent starts and two bootstraps suffice.
    rows = np.array(
        [
            [0, 0, 1, 2, 3, 5, 2, 300, 100, 0, 0, 0],
            [0, 6, 7, 8, 9, 10, 8, 300, 100, 0, 0, 0],
            [0, 60, 61, 62, 78, 80, 70, 300, 100, 0, 0, 0],
            [1, 63, 64, 65, 79, 140, 71, 300, 100, 0, 0, 0],
            [1, 64, 65, 66, 80, 149, 66, 300, 100, 0, 0, 0],
        ],
        float,
    )
    gauges = [
        np.array([[72.9, 2, 0, 0, 1, 0], [73.1, 2, 0, 0, 0, 0]]),
        np.array([[72.9, 0, 0, 1, 0, 0], [73.1, 2, 0, 0, 0, 0]]),
    ]
    assert list(assess(rows, gauges, stages=1)) == [1, 1, 0]
    assert list(assess(rows, gauges[::-1], stages=1)) == [1, 0, 1]
    assert list(assess(rows, gauges, stages=8)) == [0, 0, 0]
