"""Check credit links and the dual deadlines against independently constructed DAGs."""

import unittest

import numpy as np

from pp_slot_bound import forward, latest, occupied, previous


class TestSchedule(unittest.TestCase):
    def test_credit_and_reversal(self):
        rng = np.random.default_rng(19)
        for stages in (1, 2, 8):
            for width in (1, 2, 4, 8, 12, 16, 24):
                for _ in range(5):
                    with self.subTest(stages=stages, width=width):
                        work = rng.uniform(0.001, 0.25, (20, stages))
                        release = np.sort(rng.uniform(0.0, 0.3, 20))
                        release[1:5] = -np.inf
                        done = forward(work, release, width)
                        starts = done - work
                        for i, row in enumerate(work):
                            for k, _ in enumerate(row):
                                candidates = []
                                if i:
                                    candidates.append(done[i - 1, k])
                                if k:
                                    candidates.append(done[i, k - 1])
                                else:
                                    candidates.append(release[i])
                                    if i >= width:
                                        candidates.append(done[i - width, -1])
                                self.assertAlmostEqual(starts[i, k], max(candidates))
                        due = done[:, -1] + rng.uniform(0.05, 1.0, 20)
                        due[2:8] = np.inf
                        lim = latest(work, due, width)
                        self.assertTrue((lim >= starts - 1e-8).all())
                        for i, row in enumerate(work):
                            for k, x in enumerate(row):
                                follows = []
                                if i + 1 < len(work):
                                    follows.append(lim[i + 1, k])
                                if k + 1 < stages:
                                    follows.append(lim[i, k + 1])
                                else:
                                    follows.append(due[i])
                                    if i + width < len(work):
                                        follows.append(lim[i + width, 0])
                                self.assertAlmostEqual(lim[i, k] + x, min(follows))
                        slack = np.min(lim[:, 0] - release)
                        self.assertAlmostEqual(slack, np.min(due - done[:, -1]))
                        # Increasing the credit cannot tighten a deadline.
                        wider = latest(work, due, width + 1)
                        self.assertTrue((wider >= lim - 1e-8).all())
                        a = forward(work, release, width + 1)
                        self.assertTrue((a <= done + 1.0e-8).all())

    def test_unequal_steps(self):
        work = np.array([[1.0, 1.0], [10.0, 10.0], [1.0, 1.0], [10.0, 10.0]])
        release = np.zeros(4)
        self.assertEqual(forward(work, release, 1)[-1, -1], 44.0)
        self.assertEqual(forward(work, release, 2)[-1, -1], 41.0)
        self.assertEqual(forward(work, release, 3)[-1, -1], 32.0)

    def test_intervals(self):
        a = np.array([-1.0, 0.0, 1.0, 1.0, 3.0, 6.0])
        b = np.array([0.0, 2.0, 3.0, 1.0, 4.0, 7.0])
        np.testing.assert_allclose(occupied(a, b, 0.0, 5.0), [0.2, 0.6, 0.2])
        with self.assertRaises(ValueError):
            occupied(b, a, 0.0, 1.0)

    def test_session_order_uses_end(self):
        y = np.zeros((4, 15))
        y[:, [1, 4, 14]] = [[3, 4, 5], [1, 1.5, 1], [1, 2, 5], [9, 12, 1]]
        np.testing.assert_equal(previous(y), [2, -np.inf, -np.inf, 1.5])


if __name__ == "__main__":
    unittest.main()
