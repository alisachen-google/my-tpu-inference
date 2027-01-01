"""Verify the arrival, accounting and envelope assumptions in floor replay."""

import unittest

import numpy as np

from pp_floor_curve import aggregate, worker
from pp_floor_summary import at_speed


class FloorReplayTest(unittest.TestCase):
    @staticmethod
    def run_join(limit):
        # User 1 cannot join user 0, but the later user 2 can.
        rows = [
            (0, 0, 70, 81, 0.0, True),
            (1, 1, 120, 81, 0.0, True),
            (2, 2, 10, 81, 0.005, True),
        ]
        times = {n: (np.array([0, 400]), np.array([1.0, 1.0])) for n in (1, 2)}
        return worker((None, None), rows, times, "first", limit, 2, 1, 100, 0)

    def test_new_arrival_can_pass_blocked_head(self):
        with_skip = self.run_join(3)
        no_skip = self.run_join(0)
        np.testing.assert_allclose(with_skip[1], [0.0, 0.0, 0.025])
        np.testing.assert_allclose(no_skip[1], [0.0, 0.02, 0.035])
        self.assertAlmostEqual(with_skip[2], 0.045)
        self.assertAlmostEqual(no_skip[2], 0.06)
        self.assertAlmostEqual(with_skip[-1], no_skip[-1])
        self.assertAlmostEqual(with_skip[-1], 243.0)
        self.assertAlmostEqual(aggregate([with_skip, no_skip])["elapsed"], 0.06)

    def test_envelope_without_extrapolation(self):
        points = [dict(p90=x, rate=y) for x, y in ((300, 20), (350, 11), (400, 12))]
        self.assertAlmostEqual(at_speed(points, 350, "rate"), 16.0)
        self.assertAlmostEqual(at_speed(points, 375, "rate"), 14.0)
        self.assertIsNone(at_speed(points, 401, "rate"))
        self.assertIsNone(at_speed(points, 299, "rate"))


if __name__ == "__main__":
    unittest.main()
