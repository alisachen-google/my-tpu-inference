"""CPU-only boundary checks, independent of private input files."""

import numpy as np
import pytest
from types import SimpleNamespace
from target_mix import Turn
from pp_fifth_exposure import overlap, onsets, analyze
from pp_length_signals import episodes, held_out
from pp_join_screen import available, Candidate
from pp_join_calibration import count_before


def stream(start, duration, tokens):
    return Turn(start, start + duration, tokens, 406, 0, 0, 405, 0)


def stable():
    t = [stream(0, 1, 42), stream(0.1, 1, 88)]
    z = np.array([[0, 0.2 + i * 0.01, 2, 130, 10, 8, 1, 1, 1, 1] for i in range(18)])
    return t, z


def test_overlap():
    # Noncontiguous, touching, empty and zero-duration intervals.
    x = np.array([0, 1, 2, 5, 8, 13], dtype=int)
    y = np.array([4, 6, 7, 8, 14, 15], dtype=int)
    for a, b in (([0, 2, 5, 6], [2, 3, 5, 11]), ([], [])):
        actual = overlap(np.array(a, dtype=int), np.array(b, dtype=int), x, y)
        expected = [
            sum(max(0, min(j, e) - max(i, s)) for i, j in zip(a, b))
            for s, e in zip(x, y)
        ]
        np.testing.assert_equal(actual, expected)


def test_last_entry():
    t, z = stable()
    live, a, b, left, right, last, mx, tie, entry = onsets(t, 0, z)
    assert (
        np.all(entry == 1)
        and not tie.any()
        and np.all(last == 88)
        and np.all(mx == last)
    )
    z[3, 3] += 1
    with pytest.raises(AssertionError):
        onsets(t, 0, z)


def test_exposure_resolution():
    z = np.array([[0, i / 100, 1, 99, 10, 8, 1, 1, 1, 1] for i in range(100)])
    raw = np.array([[i / 100, 10, 1, 0, 8] for i in range(100)])
    d, _ = analyze({0: [stream(0, 1, 99)]}, 0, z[:-1], {0: raw}, 1, 4.05)
    assert d["ok"].item()
    assert d["full"].item() == 1 and d["target"].item() == 0.8
    assert d["latest"].item() == 0.99 and d["other_last_short"].item() == 0


def test_gap_and_preceding_queue():
    t, z = stable()
    z[9:, 1] += 0.6
    q = np.array([[0.17, 2, 0, 4], [0.201, 2, 0, 7], [0.893, 2, 0, 8]])
    a, b = episodes({0: t}, 0, z, 2, {0: q})
    assert len(a) == 2 and len(b) == 0
    assert list(a[:, -1]) == [4, -1]
    assert np.sum(a[:, 9]) == 18
    # A program change also breaks the group, even at identical shape.
    z[4:, 9] = 7
    a, b = episodes({0: t}, 0, z, 2, {0: q})
    assert len(a) == 1


def test_cross_fit():
    rows = np.array([[d, i * 2, i, 99, 99, i] for d in range(2) for i in range(100)])
    nb, counts, ci = held_out(rows)
    assert nb == 4
    assert list(counts) == [20, 20, 0]
    np.testing.assert_equal(ci, 100)
    with pytest.raises(ValueError):
        held_out(rows[:100])


def test_proxy_bounds():
    x = np.array(
        [[1, 8, 1, 1, 1], [2, 8, 1, 1, 1], [3, 8, 1, 1, 1], [4, 8, 1, 1, 1]], float
    )
    q = np.array([[4, 0, 0, 2], [6, 0, 0, 3], [10, 0, 0, 1]], float)
    phase = np.array([[1, 2], [3, 7], [4, 5], [6, np.nan]], float)
    first = available(x, q, phase, "first")
    lower = available(x, q, phase, "admit")
    releases = available(x, q, phase, "snapshot")
    assert np.all(lower <= releases) and np.all(releases <= first)
    assert list(releases) == [4, 7, 6, 12]
    assert list(count_before(releases, np.array([4, 6, 8, 10, 12]))) == [1, 2, 3, 3, 4]


@pytest.mark.parametrize(
    "policy",
    "local queue blend max mix scaled rms edge extreme preserve prior steps".split(),
)
def test_bounded_candidates(policy):
    selector = Candidate(policy)

    def req(n, skip=0):
        return SimpleNamespace(origin_input_ids=range(n), decode_join_bypasses=skip)

    w = [req(128, 2), req(2), req(1), req(80)]
    assert selector(w, [], 1, 1, 2) == w[:1]
    selector.progress(1, 100, 8)
    selected = selector(w, [req(123)], 2, 1, 2)
    assert selected[0] is w[0] and len(selected) == 2 and selected[0] is not selected[1]
    assert all(x.decode_join_bypasses <= 2 for x in w)
