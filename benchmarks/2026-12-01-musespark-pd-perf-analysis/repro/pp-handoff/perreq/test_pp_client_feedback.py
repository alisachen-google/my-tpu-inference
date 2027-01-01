"""Counterexamples for splitting client delays from decoder admission."""

import unittest
import numpy as np

from pp_client_barriers import plan
from pp_feedback_decode import exercise, report
from pp_serve_events import run
from pp_serve_clock import work


def _clock(cap=5):
    return {
        n: ([10, 90, 1024], [n * 0.4, n * 0.5, n * 0.625], [32] * 3)
        for n in range(1, cap + 1)
    }


def _sample(rows):
    data = np.zeros((len(rows), 15))
    for i, (s, f, e, sid, tok) in enumerate(rows):
        data[i, [1, 2, 3, 4, 5, 6, 8, 14]] = [
            s,
            (s + f) * 0.5,
            f,
            e,
            tok,
            3,
            1 if e > f else 0,
            sid,
        ]
    return data


def _play(x, p, w, cap, **args):
    same = {i: ([0, 1000], [1.0, 1.0], [32, 32]) for i in range(1, cap + 1)}
    return exercise(
        x, np.asarray(w), same, p, np.zeros(len(x), int), cap, replicas=1, **args
    )


class Feedback(unittest.TestCase):
    def test_forks_and_successor(self):
        # Third request starts after both, but the first two overlap.
        x = _sample([(0, 1, 4, 0, 80), (1, 2, 5, 1, 70), (7, 8, 9, 0, 20)])
        p = plan(x, [0] * 3, "barrier")
        self.assertEqual(p.degree, [0, 0, 2])
        self.assertEqual(p.gap, [0, 1, 2])
        z = _play(x, p, [8, 3, 1], 2)
        np.testing.assert_allclose(z[0], [0, 1, 11])
        np.testing.assert_allclose(z[3], [9, 5, 13])
        for mode, release in [("near", 12), ("chain", 12)]:
            q = plan(x, [0] * 3, mode)
            self.assertEqual(q.degree, [0, 0, 1])
            self.assertEqual(_play(x, q, [8, 3, 1], 2)[0][2], release)

    def test_root_limit_follows_actual_departures(self):
        x = _sample(
            [(0, 1, 5, 0, 80), (1, 2, 6, 1, 80), (7, 8, 11, 2, 5), (9, 10, 13, 3, 15)]
        )
        p = plan(x, [0, 1, 2, 3], "barrier")
        self.assertEqual(p.cap, 2)
        self.assertEqual(p.openings, [0, 1, 2, 2])
        # Root 1 leaves first at t=6, then root 0 at t=9. Preserve gaps.
        z = _play(x, p, [8, 4, 3, 3], 2)
        np.testing.assert_allclose(z[0], [0, 1, 8, 11])

    def test_zero_service_and_equal_timestamps(self):
        x = _sample(
            [(0, 1, 3, 0, 10), (0, 1, 3, 1, 80), (3, 4, 4, 0, 50), (4, 5, 6, 0, 40)]
        )
        p = plan(x, [0, 1, 0, 0], "barrier")
        z = _play(x, p, [2, 2, 0, 1], 2)
        np.testing.assert_allclose(z[3], x[:, 4])
        self.assertEqual(z[-2], 0)

    def test_fill_floor_stay_in_order(self):
        x = _sample(
            [
                (0, 1, 8, 0, 150),
                (0.1, 2, 9, 1, 1),
                (0.2, 3, 6, 2, 110),
                (0.3, 4, 5, 3, 1),
            ]
        )
        p = plan(x, list(range(4)), "barrier")
        z = _play(x, p, [7, 7, 3, 1], 4, budget=100, handicap=-1)
        np.testing.assert_allclose(z[2], [1, 2, 8, 9])
        self.assertGreater(z[-1], 0)

    def test_fractional_budget(self):
        x = _sample(
            [
                (0, 1, 8, 0, 20),
                (0.1, 2, 9, 1, 20),
                (0.2, 3, 7, 2, 45),
                (0.3, 4, 5, 3, 10),
            ]
        )
        p = plan(x, list(range(4)), "barrier")
        for cond, third in [(False, 3), (True, 8)]:
            z = _play(x, p, [7, 7, 4, 1], 4, budget=100, proportional=cond, handicap=-1)
            self.assertEqual(z[2][2], third)
        x[2, 5] = 35
        z = _play(x, p, [7, 7, 4, 1], 4, budget=100, proportional=True, handicap=-1)
        self.assertEqual(z[2][2], 3)

    def test_priority_width(self):
        x = _sample([(0, 1, 8, 0, 20), (0.1, 2, 9, 1, 20), (0.2, 3, 4, 2, 80)])
        p = plan(x, [0, 1, 2], "barrier")
        for h, width, starts in [
            (0, 1, [1, 8, 15]),
            (10, 2, [1, 9, 8]),
            (75, 2, [1, 8, 15]),
        ]:
            z = _play(x, p, [7, 7, 1], 1, handicap=h, width=width)
            np.testing.assert_allclose(z[2], starts)
            self.assertEqual(report(x, np.array([7, 7, 1]), z, 1)["full"], 1)

    def test_fifo_without_links_matches_independent_scheduler(self):
        # The event model and the vectorized release code share only a service table.
        rng = np.random.default_rng(7731)
        for cap in (2, 3, 4, 5):
            table = _clock()
            for budget in (0, 150, 290):
                m = 120
                starts = rng.uniform(0, 2, m)
                starts.sort()
                x = _sample(
                    [
                        (
                            s,
                            s + rng.uniform(0, 2),
                            10 + i / 100,
                            i,
                            rng.integers(1, 120),
                        )
                        for i, s in enumerate(starts)
                    ]
                )
                p = plan(x, list(range(m)), "chain")
                self.assertEqual(p.cap, m)
                side = rng.integers(0, 2, m)
                w = rng.uniform(0.25, 7, m)
                out = exercise(x, w, table, p, side, cap, budget, handicap=-1)
                ref = run(
                    x, w, table, side, cap, floor=2 if budget else cap, budget=budget
                )
                for a, b in zip(out[2:6], ref[:4], strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-8, rtol=0)
                np.testing.assert_allclose(out[0], starts)

    def test_calibrated_nonuniform_clock(self):
        x = _sample(
            [(0, 1, 5, 0, 20), (1, 2, 4, 1, 80), (4.5, 6, 7, 1, 90), (5.5, 7, 8, 0, 33)]
        )
        table = _clock(2)
        w = work(x[:, 3], x[:, 4], x[:, 5], table)[0]
        p = plan(x, [0, 0, 0, 0], "barrier")
        z = exercise(x, w, table, p, np.zeros(4), 2, replicas=1)
        np.testing.assert_allclose(z[3], x[:, 4])


if __name__ == "__main__":
    unittest.main()
