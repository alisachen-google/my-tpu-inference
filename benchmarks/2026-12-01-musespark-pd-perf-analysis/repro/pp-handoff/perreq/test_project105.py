"""Synthetic fixed-window, matching, and clock tests with no trace data."""

import unittest
from unittest.mock import patch

import numpy as np

from near105 import collect
from project105 import fixed, matched, projection


def one(n):
    rows = np.zeros((n, 14))
    rows[:, 2] = 1
    rows[:, 12] = 101
    rows[:, 13] = 100
    return rows


class Effects(unittest.TestCase):
    def test_duplicate_events_charge_one_gap(self):
        r = one(3)
        a = np.zeros((2, 20))
        a[:, 0] = [0, 1]
        a[:, 3] = 2
        a[:, 4] = [10, 11]
        a[:, 6:9] = [18, 6, 24]
        a[:, 10] = 28
        a[:, 15] = [0.204, 0.205]
        c, x = fixed(r, a, r[:, 13], np.array([4.0, 4.0, 0.0]))
        self.assertEqual(c["cycles"], 1)
        self.assertEqual(c["offers"], 2)
        self.assertEqual([w[0] for w in x], [0.005, 0.005, 0.018])
        self.assertAlmostEqual(x[0][-1], 100 / 0.995, places=4)

    def test_other_decoder_is_unchanged(self):
        r = one(2)
        r[0, 3] = 1
        y = projection(r, np.r_[r[:, 13], 100.0], [[[0, 0.1]], []])
        self.assertEqual(y[1], 1)
        self.assertEqual(y[-1], 100.0)

    def test_reject_overlaps(self):
        r = one(1)
        with self.assertRaises(AssertionError):
            projection(r, r[:, 13], [[[0.1, 0.21], [0.2, 0.3]], []])

    def test_matching_role_shape_and_window(self):
        a = np.zeros((7, 20))
        a[:, 3] = 1
        a[:, 11:13] = 4
        a[0, 11:13] = 3
        a[1, 1] = 1
        a[2, 19] = 1
        a[:, 15] = [40, 40, 40, 500, 90, 40, 41]
        a[5:, 16] = 131072
        a[:, 17] = 140000
        a[:, 6] = [0, 0, 0, 0, 2, 15, 9]
        v = matched(a)
        self.assertEqual(v[0], 1)
        self.assertEqual(v[5], 13)
        self.assertFalse(matched(a, horizon=30))

    def test_between_host_launches(self):
        rows = one(4)
        marks = np.array([[1.0, 2.0], [2.01, 1.0], [2.02, 0.0], [2.2, 0.0]])
        x = np.array([[2, 100, 4, 4, 10, 1]])
        values = (
            x,
            *[
                np.array([2e6 + j])
                for j in (0, 1, 10000, 24000, 30000, 31000, 100000, 90000)
            ],
        )
        with patch("near105.stream", return_value=values):
            from pathlib import Path

            out = collect(rows, marks, Path("."), "synthetic")
        self.assertEqual(len(out), 2)
        np.testing.assert_array_equal(out[:, 3], [2, 2])
        np.testing.assert_array_equal(out[:, 6], [20, 20])


if __name__ == "__main__":
    unittest.main()
