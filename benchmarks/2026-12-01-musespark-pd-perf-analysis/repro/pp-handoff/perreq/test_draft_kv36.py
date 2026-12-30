"""Unit tests for the private-record comparator. Uses synthetic fields only."""

import unittest

import numpy as np

from draft_kv36 import clean, compare, steady_cycles


class TestDraftKV(unittest.TestCase):
    def test_changed_and_identical(self):
        self.assertEqual(clean("$3,456."), "3456")
        a = {i: dict(isl=10, pick="4", finish="stop") for i in range(3)}
        b = {i: dict(isl=10, pick="5", finish="stop") for i in reversed(a)}
        b[0]["finish"] = "length"
        gold = {0: "4", 1: "5", 2: "6"}
        z = compare(a, b, gold)
        self.assertEqual((z["lost"], z["gained"]), (1, 1))
        self.assertEqual(z["capped"], [0, 1])
        self.assertEqual(compare(a, a, gold)["ci95_pp"], [0, 0])
        b[0]["isl"] += 1
        with self.assertRaises(ValueError):
            compare(a, b, gold)

    def test_complete_consecutive_intervals(self):
        starts = np.array([0, 9000, 18000, 27000, 87000, 96000])
        phases = np.array([0, 500, 800, 8800, 8850, 8890])
        tracks = starts[:, None, None] + phases[None, None, :] + np.arange(8)[None, :, None]
        d = np.array([1, 1, 1, 2, 2, 2])
        t = np.array([4, 4, 5, 5, 5, 5])
        ok = np.array([True, True, True, True, True, False])
        labels, v = steady_cycles(tracks, d, t, ok, 50)
        self.assertEqual(labels.tolist(), [4])
        np.testing.assert_allclose(v, [[9, 8, 0.5, 0.5]])
        tracks[0, :, 3] += 300
        with self.assertRaises(ValueError):
            steady_cycles(tracks, d, t, ok, 50)


if __name__ == "__main__":
    unittest.main()
