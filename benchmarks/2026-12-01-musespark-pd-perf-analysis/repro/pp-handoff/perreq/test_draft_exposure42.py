"""Synthetic timing cases for draft_exposure42."""

import unittest
import numpy as np
from draft_exposure42 import attribution, cycles, ranges


class TestDraftTime(unittest.TestCase):
    def setUp(self):
        self.tr = np.zeros((2, 8, 6), dtype=np.int64)
        self.tr[0, :, 2:4] = [1100, 3000]
        self.tr[0, 3, 3] = 4000
        self.tr[1, :, :3] = [3500, 8500, 9800]
        self.tr[1, 7, :3] = [4500, 9200, 9950]
        self.fd = np.full((2, 8), 3900)
        self.both = np.ones(2, bool)

    def sample(self):
        return cycles(self.tr, self.both, 1100, 9950)

    def test_latest_rank(self):
        j, spans = self.sample()
        np.testing.assert_array_equal(j, [1])
        np.testing.assert_array_equal(spans, [[1100, 4000, 4500, 9200, 9950]])
        stats = attribution(self.tr, j, spans, self.fd)
        for key in ("all", "slow0", "slow8", "either"):
            np.testing.assert_array_equal(
                stats[key],
                [1, 1, 5000, 500, 500, 4000, 4700, 3700, 2900, 500, 750, 8850, 1],
            )
        area = ranges(spans, self.tr, j)
        for name in ("tc0_slow_cap", "all_slow_cap", "cap_1ms"):
            np.testing.assert_array_equal(area[name], [[5500], [9200]])
        np.testing.assert_array_equal(area["draft_5pct"], [[8965], [9200]])
        np.testing.assert_array_equal(area["target_5pct"], [[3855], [4000]])

    def test_early_finish(self):
        self.tr[1, 0, :2] = [3200, 3850]
        j, spans = self.sample()
        stats = attribution(self.tr, j, spans, self.fd)
        self.assertEqual(stats["slow0"][0], 0)
        np.testing.assert_array_equal(stats["slow8"][:6], [1, 0, 650, 650, 0, 0])
        area = ranges(spans, self.tr, j)
        np.testing.assert_array_equal(area["tc0_slow_cap"], [[9200], [9200]])

    def test_wait_before_last_rank_is_excluded(self):
        self.tr[1, 7, 0] = 8600
        j, spans = self.sample()
        stats = attribution(self.tr, j, spans, self.fd)
        self.assertEqual(stats["slow8"][0], 0)
        np.testing.assert_array_equal(
            stats["slow0"][:8], [1, 0, 5000, 500, 4500, 0, 600, 0]
        )
        np.testing.assert_array_equal(
            ranges(spans, self.tr, j)["cap_1ms"], [[9200], [9200]]
        )

    def test_filter(self):
        for lo, hi in ((1101, 9950), (1100, 9949)):
            self.assertEqual(cycles(self.tr, self.both, lo, hi)[0].size, 0)
        self.both[1] = False
        self.assertEqual(self.sample()[0].size, 0)

    def test_invalid_order(self):
        self.tr[1, 7, 0] = 3950
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.sample()
        self.tr[1, 7, 0] = 9250
        with self.assertRaisesRegex(ValueError, "Reversed"):
            self.sample()


if __name__ == "__main__":
    unittest.main()
