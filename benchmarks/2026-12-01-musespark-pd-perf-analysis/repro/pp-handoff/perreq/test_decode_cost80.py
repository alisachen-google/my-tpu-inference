"""Synthetic checks for the context/stream overlap calculation."""

import unittest
import numpy as np
from decode_cost80 import integral, projected, fit
from test_target_exposure79 import row, cycle


class CostTest(unittest.TestCase):
    def test_gaps_edges_and_density(self):
        left = np.array([1, 5])
        right = np.array([3, 7])
        at = np.arange(9)
        v = integral(left, right, np.array([0.75, 0.25]), at)
        np.testing.assert_allclose(v, [0, 0, 0.75, 1.5, 1.5, 1.5, 1.75, 2, 2])

    def test_bad_interval(self):
        with self.assertRaises(ValueError):
            integral(np.array([0, 1]), np.array([2, 3]), np.ones(2), [2])
        with self.assertRaises(ValueError):
            integral(np.array([0]), np.array([1]), np.array([1.01]), [2])

    def test_fractional_off_worker_and_unphysical(self):
        clients = np.stack([row(0, 5, 100), row(1, 5, 200)])
        a = np.array(
            [
                cycle(0, 4.95, 3, 100),
                cycle(0, 5.1, 4, 50),
                cycle(0, 5.3, 3, 2),
                cycle(1, 5.98, 3, 50),
            ]
        )
        a[:, 3] = 201000
        fitted = projected(clients, a, 3, 5.0, 1000)
        np.testing.assert_allclose(fitted, [[100, 0.005], [200, 0.004]])
        skipped = projected(clients, a, 3, 5.0, 300000)
        np.testing.assert_allclose(skipped[:, 1], 0.0)

    def test_exact_slope(self):
        rows = []
        for w in (0, 1):
            for i in range(50):
                t = 6.0 * i
                extra = (i % 2) * 200000
                for j in range(6):
                    rows.append(
                        [
                            w,
                            t + j * 0.010,
                            4,
                            100000 + extra,
                            10,
                            8 + extra * 2.5e-6,
                            0.7,
                            0.3,
                            99,
                            8,
                        ]
                    )
        result = fit(np.asarray(rows), 4, 200000)
        self.assertEqual(result["n"], 50)
        self.assertAlmostEqual(result["slope"], 0.25)
        self.assertEqual(result["workers"], [0.25, 0.25])


if __name__ == "__main__":
    unittest.main()
