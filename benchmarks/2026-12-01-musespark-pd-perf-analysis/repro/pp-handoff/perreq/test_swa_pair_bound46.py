"""Synthetic tests for the width-eight SWA coverage bound."""

import unittest

import numpy as np

from swa_pair_bound46 import bound, fast_four, max_exposure


def fixture(n=128):
    a = np.zeros((n, 10))
    a[:, 1] = 10000 + np.arange(n) * 0.01
    a[:, 2:8] = [3, 235000, 10, 8, 1, 1]
    return a


class BoundTest(unittest.TestCase):
    def test_metadata(self):
        for p in range(524288):
            self.assertEqual(fast_four(p), p >= 2048 and p % 512 == 0)
        with self.assertRaises(ValueError):
            fast_four(-1)

    def test_gap(self):
        self.assertEqual(max_exposure([1] * 64), 1)
        self.assertEqual(max_exposure([1] * 65), 2)
        self.assertEqual(max_exposure([4, 6] + [0] * 62 + [4]), 8)
        self.assertEqual(max_exposure([4, 9] + [0] * 62 + [4]), 9)
        with self.assertRaises(ValueError):
            max_exposure([1, np.nan])

    def test_reroute(self):
        x = fixture()
        self.assertEqual(bound(x)["max_hits"], 2)
        self.assertAlmostEqual(bound(x)["max_time_pct"], 1.25)
        for col in [0, 1, 2, 3, 8, 9]:
            y = x.copy()
            y[10:, col] += -1 if col == 2 else 1
            self.assertEqual(bound(y)["max_hits"], 3)

    def test_split(self):
        x = fixture()
        x[42, 2] = 4
        self.assertEqual(bound(x)["short"], 127)
        self.assertEqual(bound(x)["max_hits"], 3)
        x[1, 1] = x[0, 1]
        with self.assertRaises(ValueError):
            bound(x)

    def test_corrupt(self):
        for col, value in [(4, 0), (5, 11), (9, np.inf)]:
            x = fixture()
            x[0, col] = value
            with self.assertRaises(ValueError):
                bound(x)
        with self.assertRaises(ValueError):
            bound(fixture()[:, 1:])


if __name__ == "__main__":
    unittest.main()
