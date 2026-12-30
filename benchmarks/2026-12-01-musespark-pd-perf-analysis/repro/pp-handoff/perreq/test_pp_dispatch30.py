"""Unit checks for the dispatch occupancy clock and event joins."""
import unittest

import numpy as np

from pp_dispatch30 import divide, fractions, summary, trace


class OccupancyTest(unittest.TestCase):
    def test_gap_split(self):
        self.assertEqual(divide(2, 9, 3, 6), (1, 3, 3))
        self.assertEqual(divide(2, 1, 3, 6), (0, 0, 0))
        self.assertEqual(divide(2, 3, 2, 6), (0, 1, 0))
        self.assertEqual(divide(2, 4, 1, 1), (0, 0, 2))
        self.assertEqual(divide(2, 4, 4, 4), (2, 0, 0))
        with self.assertRaises(ValueError):
            divide(2, 5, 4, 3)

    def test_clipped_half_open_seconds(self):
        out = np.zeros((3, 2))
        fractions(5, 4, 5.5, out, 0)
        fractions(5, 5.5, 7, out, 1)
        fractions(5, 7, 10, out, 0)
        np.testing.assert_allclose(out, [[0.5, 0.5], [0, 1], [1, 0]])

    @staticmethod
    def profile():
        # At 10.0 P0 is free, but two previous requests occupy the pipeline.
        # One finishes at 10.25, the last at 10.5, next submission at 10.75.
        return dict(
            ORDER=("first", "last"),
            idx={tag: {i: i for i in range(4)} for tag in ("first", "last")},
            R=[3], A=10, B=12,
            al={"first": {3: (10.75, 11.0, 7)},
                "last": {0: (9, 9.75, 3), 1: (9.75, 10.25, 4),
                         2: (10, 10.5, 5), 3: (10.8, 11.5, 7)}},
            prev={"first": {3: 10.0}, "last": {3: 10.5}},
        )

    def test_conservation_and_downstream_service(self):
        segment, service = trace(self.profile(), 2)
        np.testing.assert_allclose(segment, [[0.25] * 4, [0] * 4])
        np.testing.assert_allclose(service, [[10.75, 7, 0.25, 0.5]])

    def test_skip_discontinuous_or_impossible_matches(self):
        g = self.profile()
        del g["idx"]["last"][1]
        with self.assertRaisesRegex(ValueError, "no contiguous"):
            trace(g, 2)
        g = self.profile()
        g["al"]["first"][3] = (10.1, 11.0, 7)
        with self.assertRaisesRegex(ValueError, "no contiguous"):
            trace(g, 2)

    def test_no_charge_for_partial_seconds(self):
        segment, _ = trace(self.profile(), 2)
        feed = np.zeros((2, 25))
        feed[:, 0] = [10, 11]
        feed[:, 1] = [0.25, 0.1]
        feed[:, 2] = 1
        feed[:, 3] = 5
        feed[:, 7] = 4
        feed[:, 16] = 2
        records = list(summary("pilot", segment, feed, 10, 4))
        self.assertEqual([r["cohort"] for r in records], ["matched", "queue5", "queue1"])
        self.assertEqual(records[0]["covered_s"], 1)
        self.assertAlmostEqual(records[0]["full_vacant_s"], 0.0625)
        feed[1, 0] = 10
        with self.assertRaisesRegex(ValueError, "bad UTC"):
            list(summary("pilot", segment, feed, 10, 4))


if __name__ == "__main__":
    unittest.main()
