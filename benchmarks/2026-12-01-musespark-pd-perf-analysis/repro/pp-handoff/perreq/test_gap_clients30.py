"""Check timestamp rounding and occupancy against direct intersections."""

from types import SimpleNamespace
import numpy as np
from gap_clients30 import integral, occupancy, phases, PHASES


def test_integral():
    rng = np.random.default_rng(300)
    for n in (1, 3, 18, 300):
        intervals = np.sort(rng.random(2 * n) * 1000).reshape((-1, 2))
        at, total = integral(intervals)
        query = np.concatenate(
            (intervals.ravel(), rng.random(100) * 1000, [-6, 0, 1e5])
        )
        exact = np.maximum(
            0.0, np.minimum(query[:, None], intervals[:, 1]) - intervals[:, 0]
        ).sum(axis=1)
        np.testing.assert_allclose(at(query), exact, atol=1e-9)
        assert abs(total - exact[-1]) < 1e-9


def test_occupancy():
    turn = SimpleNamespace(start=0.5, prompt=1000, ttft=4.0)
    room = {k: dict(time=v, prompt=1000) for k, v in zip(PHASES, [0, 2, 3])}
    t = phases(turn, room)
    assert t.shape == (3, 3)
    np.testing.assert_allclose(t[1], [0, 2, 3])
    a = np.column_stack((np.full(3, 0.5), t + 0.5, np.full(3, 4.5)))
    active = np.array([[0.5, 4.5, 6], [2, 4, 6]])
    at, secs = integral([(0, 2.5), (3, 5)])
    mid, b = occupancy(at, secs, np.array([a]), np.array([[2, 4]]), active)
    np.testing.assert_allclose(mid * secs, [0, 2, 0.5, 1, 1.5, 1.5, 6.5])
    for t1 in np.linspace(0.5, 1, 3):
        for t2 in np.linspace(2, 3, 5):
            for t3 in np.linspace(3, 4, 5):
                true = np.diff(at(np.array([0.5, t1, t2, t3, 4.5])))
                assert (
                    (true >= b[0] * secs - 1e-9) & (true <= b[1] * secs + 1e-9)
                ).all()
    assert phases(turn, None) is None
    room["admit"]["prompt"] = 1001
    assert phases(turn, room) is None


if __name__ == "__main__":
    test_integral()
    test_occupancy()
    print("Checked cumulative lengths, clipped timestamps and exact occupancy.")
