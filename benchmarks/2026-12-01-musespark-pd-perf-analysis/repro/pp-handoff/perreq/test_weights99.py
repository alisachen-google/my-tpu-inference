"""Geometry and interval checks for stable-cycle weighting."""

import unittest

import numpy as np

from weights99 import report, weights


class TestWeights(unittest.TestCase):
    def test_unaffected_shape(self):
        self.assertIn("skip", next(report([], [], [], {}, 3)))

    def test_clock_membership(self):
        rows = np.zeros((4, 14))
        rows[:, 1:3] = [[1, 3], [2, 4], [1, 5], [2, 5]]
        rows[:, 3] = [0, 0, 1, 1]
        rows[:, 5] = [12, 19, 5, 8]
        cyc = np.array(
            [
                [0, 2, 2, 31],
                [0, 2.5, 2, 31],
                [1, 2.5, 2, 13],
                [1, 3.0, 2, 13],
                [1, 4.99, 2, 13],
                [0, 3, 1, 19],
            ]
        )
        w, counts = weights(rows, cyc, 2)
        self.assertEqual(counts, [(2, 2), (3, 3)])
        self.assertEqual(w.tolist(), [2, 2, 3, 3])
        one, _ = weights(rows, cyc, 1)
        self.assertEqual(one.tolist(), [0, 1, 0, 0])

    def test_wrong_prompt_is_excluded(self):
        rows = np.zeros((1, 14))
        rows[0, 1:3] = [1, 5]
        rows[0, 5] = 19
        cyc = np.array([[0, 2, 1, 11], [0, 3, 1, 19], [0, 5, 1, 19]])
        w, counts = weights(rows, cyc, 1)
        self.assertEqual(counts, [(3, 1), (0, 0)])
        self.assertEqual(w.tolist(), [1])


if __name__ == "__main__":
    unittest.main()
