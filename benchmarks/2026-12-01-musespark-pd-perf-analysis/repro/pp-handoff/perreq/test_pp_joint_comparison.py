"""Regression checks for multi-arm AgentX comparisons."""

import unittest

from pp_joint_comparison import compare, matched, windows
from target_mix import Turn


def row(s, e, p=64, o=4, r=200):
    return Turn(s, e, p, o, 10, 1, r, 1)


class TestWindows(unittest.TestCase):
    def test_shared_and_elapsed(self):
        result = list(windows([(5, 15), (0, 10), (4, 14)], 1))
        self.assertEqual(result[0], ("utc", 0, [(5, 10)] * 3))
        self.assertEqual(result[1], ("utc", 1, [(6, 9)] * 3))
        self.assertEqual(result[2], ("elapsed", 0, [(5, 15), (0, 10), (4, 14)]))
        self.assertEqual(result[3], ("elapsed", 1, [(6, 14), (1, 9), (5, 13)]))
        self.assertRaises(ValueError, list, windows([(0, 1), (1, 3)], 0))
        self.assertRaises(ValueError, list, windows([(5, 0)], 1))

    def test_discard_drain_from_completion_rates(self):
        sample = {1: row(1, 8), 2: row(9, 12)}
        out = list(compare([sample] * 3, [1, 2, 3], [(0, 10)] * 3))
        self.assertEqual(len(out), 2)
        for rate, d in zip(out[0]["rates"], [1, 2, 3], strict=True):
            self.assertEqual(rate["completed"], 1)
            self.assertAlmostEqual(rate["total"], 68 / 10 / (4 * (1 + d)))
        self.assertEqual(out[0]["common"]["n"], 1)

    def test_joint_rate_coverage(self):
        a = {1: row(1, 4), 2: row(3, 9), 3: row(4, 9)}
        b = {1: row(1, 4, p=63), 2: row(3, 9, r=0), 3: row(4, 10)}
        c = {1: row(1, 4), 2: row(3, 9)}
        out = matched([a, b, c], [(0, 10)] * 3)
        self.assertEqual(out["common"]["n"], 2)
        self.assertEqual(out["common"]["rate_n"], 1)
        self.assertEqual(out["equal_lengths"]["n"], 1)
        self.assertEqual(out["equal_lengths"]["rate_n"], 0)
        self.assertIsNone(out["equal_lengths"]["runs"][2]["rate10"])


if __name__ == "__main__":
    unittest.main()
