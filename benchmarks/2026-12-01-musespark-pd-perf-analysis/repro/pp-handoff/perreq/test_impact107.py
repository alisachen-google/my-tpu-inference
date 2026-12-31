"""Synthetic checks for per-query savings, expansion and timeline accounting."""

import unittest

import numpy as np

from front106 import report
from impact107 import compute, sensitivity


class ImpactTest(unittest.TestCase):
    def setUp(self):
        self.rows = np.zeros((2, 14))
        self.rows[:, 1] = 5.0
        self.rows[:, 2] = 6.0
        self.rows[:, 3] = [0, 1]
        self.rows[:, 12] = 101.0
        self.rows[:, 13] = 100.0
        self.rates = [100.0, 100.0]

    def test_regression(self):
        result = compute(self.rows, self.rates, [[[5.0, 5.5, -1]], []])
        self.assertEqual(result[1:3], [0.0, 0.5])
        self.assertLess(result[-1], 100.0)

    def test_other_decoder_untouched(self):
        result = compute(self.rows, self.rates, [[[5.0, 5.5, 1]], []])
        self.assertEqual(result[1:3], [0.5, 0.0])
        self.assertGreater(result[-1], 100.0)
        self.assertLess(result[-1], 110.0)

    def test_shared_cycle(self):
        near = np.zeros((2, 17))
        near[:, 0] = [0, 1]
        near[:, 4] = 20.0
        near[:, 6] = 10.0
        near[:, 8] = 11.0
        near[:, 10] = 40.0
        near[:, 15] = 5.05
        result = sensitivity(self.rows, near, self.rates, np.array([15.0, 3.0]))
        self.assertEqual(result[0:3], [1, 0.01, 0.0])
        result = sensitivity(self.rows, near, self.rates, np.array([5.0, -3.0]))
        self.assertEqual(result[0:3], [1, 0.002, 0.0])

    def test_one_sync_overlap(self):
        stages = [np.array([[1.0, 1.2, 0], [1.02, 1.23, 0], [2.0, 2.2, 0]])]
        # The first interval begins after two submissions. Only the single wait
        # has a known duration. The second aggregate contributes no overlap.
        y = np.array([[0, 60, 1, 150, 150, 1.1, 2], [0, 120, 3, 480, 260, 1.5, 1]])
        out = report(y, stages)
        self.assertEqual(out[:7], (2, 4, 630, 2, 1, 1, 1))
        np.testing.assert_allclose(out[7:], [150.0, 130.0, 100.0])


if __name__ == "__main__":
    unittest.main()
