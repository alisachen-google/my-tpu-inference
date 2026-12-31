"""Validate aligned headroom estimates and baseline comparisons."""

import unittest

from kv_headroom83 import estimate


class Headroom(unittest.TestCase):
    def test_known_control(self):
        for sizes in ((6614784, 411648), (7658240, 477184)):
            self.assertEqual(estimate(*sizes, 16, 0), sizes)

    def test_budget(self):
        for full, window in ((6614784, 411648), (7658240, 477184)):
            for divisor in (16, 64):
                prev = 0
                for delta in (0, 1, 256, 970, 1240):
                    n, w = estimate(full, window, divisor, delta)
                    self.assertEqual(n % 256, 0)
                    self.assertEqual(w % 2048, 0)
                    self.assertGreaterEqual(n, prev)
                    self.assertLessEqual(w * divisor, n)
                    self.assertLess(n - w * divisor, 2048 * divisor)
                    self.assertLessEqual(
                        n * 4096 + w * 14336,
                        full * (4096 + 14336 // 16) + (delta << 20),
                    )
                    prev = n

    def test_logged_pool_then_increase(self):
        self.assertEqual(estimate(6614784, 411648, 16, 1), (6614784, 411648))
        self.assertEqual(estimate(6614784, 411648, 16, 2), (6615040, 411648))

    def test_invalid(self):
        for args in (
            (1, 2048, 16, 1),
            (256, 1, 64, 0),
            (256, 2048, 0, 0),
            (256, 2048, 64, -1),
            (-256, 2048, 16, 0),
            (256, 0, 16, 0),
            (6614784, 413696, 16, 0),
        ):
            with self.assertRaises(ValueError):
                estimate(*args)
