"""Synthetic boundaries for PP draft cycle and client sensitivity reports."""

import unittest

import numpy as np

from pp_draft_neighbors import centered, comparison, eligible, pairs
from pp_draft_client import overlap, spans


class TestProfile(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((21, 6))
        self.x[:, 0] = np.arange(21) * 0.01
        self.x[:, 1:] = [10, 4, 4, 6, 1]
        self.x[[1, 5, 6, 18], 5] = 5
        self.keep = np.ones(len(self.x), bool)
        self.groups = np.zeros(len(self.x), int)

    def test_gap_and_mask(self):
        self.x[5:, 0] += 0.03
        self.keep[10] = False
        got = np.where(~centered(self.x, self.keep, 1))[0]
        np.testing.assert_array_equal(got, [0, 4, 5, 9, 10, 11, 20])
        self.assertFalse(centered(self.x, self.keep, 100).any())

    def test_queue_order_and_staleness(self):
        valid, groups = eligible(
            self.x, np.array([[0.01, 4, 8, 2], [0.03, 4, 0, 0]]), 0, 1, 4, 0.025
        )
        np.testing.assert_array_equal(np.flatnonzero(valid), [2, 3, 4, 5])
        np.testing.assert_array_equal(groups[valid], [3, 3, 0, 0])

    def test_pairs_and_distance(self):
        p = pairs(self.x, self.keep, self.groups, 1, 0.1, 4, True)
        self.assertEqual(len(p), 2)
        np.testing.assert_array_equal(p, [[1, 8], [18, 15]])
        self.assertTrue((abs(p[:, 0] - p[:, 1]) > 2).all())
        d = comparison(self.x, p, 1, 4)
        np.testing.assert_allclose(d[:, 2], 4)
        np.testing.assert_allclose(d[:, 5], 0)
        np.testing.assert_allclose(d[:, 8], 1)
        self.groups[[1, 18]] = 1
        self.assertEqual(len(pairs(self.x, self.keep, self.groups, 1, 0.1, 4, True)), 0)
        self.assertEqual(
            len(pairs(self.x, self.keep, self.groups, 1, 0.01, 4, False)), 0
        )

    def test_client_overlap(self):
        a = np.array([10, 20, 30]) * 1000
        b = np.array([15, 26, 35]) * 1000
        e = np.array([[1, 12, 13, 16, 24, 40], [11, 22, 25, 35, 29, 50]]) * 1000
        np.testing.assert_allclose(
            overlap(a, b, e, 2), np.array([0, 3, 5, 7, 2, 0]) * 0.001
        )
        self.assertEqual(overlap(a, b, e, 7).sum(), 0)

    def test_ranks(self):
        tr = np.zeros((22, 2, 6))
        self.x[:, 0] += 1
        tr[:, 1, 2] = np.arange(22) * 10000 + 1000000
        tr[1:, 0, 1] = tr[1:, 1, 2] - 20
        tr[1:, 1, 0] = tr[1:, 0, 1] - self.x[:, 5] * 1000
        mask = self.x[:, 5] > 4
        a, b = spans(self.x, tr, mask)
        np.testing.assert_array_equal(b - a, 5000)
        tr[1, 1, 2] += 50
        with self.assertRaises(AssertionError):
            spans(self.x, tr, mask)


if __name__ == "__main__":
    unittest.main()
