"""Invariants for observational PP short-batch screens."""

import unittest
import numpy as np
from pp_short_reach import partial
from pp7_splice import replay
from pp7_urgent import costs
from pp_query_groups import blocks


class TestShort(unittest.TestCase):
    def test_partial(self):
        p = np.arange(0, 2**20, 256)[:, None]
        w = np.arange(1, 513, dtype=int)[None, :]
        parent = blocks(p, w)[1]
        broad = partial(p, w, 512, False)
        fine = partial(p, w, 512, True)
        self.assertTrue(np.all(fine <= 0) and np.all(broad >= 0))
        self.assertTrue(np.all(parent + fine > 0))
        np.testing.assert_array_equal(broad[4, :256], np.full(256, 256 * 1024))
        self.assertTrue(np.all(broad[:, 256:] == 0) and np.all(fine[-1, -128:] == 0))
        self.assertTrue(np.all(broad[:4] == 0) and np.all(fine[:4] == 0))
        np.testing.assert_array_equal((-fine[4, :128]), np.full(128, 128 * 1024))

    def test_replay(self):
        v = np.zeros((100, 8, 4))
        rng = np.random.default_rng(11)
        for i in range(len(v)):
            for j in range(8):
                earlier = v[i - 1, j, 2] if i else 5.0
                ready = v[i, j - 1, 2] if j else v[i - 12, 7, 2] if i >= 12 else earlier
                start = max(earlier, ready) + rng.uniform(0.0002, 0.008)
                v[i, j] = (
                    start - 0.001,
                    start,
                    start + rng.uniform(0.020, 0.125),
                    earlier,
                )
        clock = costs(v)
        for strict in (False, True):
            base = replay(clock, {}, 12, 100, strict)
            np.testing.assert_array_equal(base[:, 0], np.arange(12, 100))
            np.testing.assert_allclose(base[:, 1], 0, atol=1e-10)
            # Preserve all 8 device costs of the first step, remove the
            # middle two and compare with the third measured completion.
            x = replay(clock, {20: (22, clock[2][20])}, 12, 100, strict)
            np.testing.assert_array_equal(x[:, 0], np.r_[12:20, 22:100])
            self.assertAlmostEqual(x[8, 1], v[20, 7, 2] - v[22, 7, 2])
            self.assertTrue(np.max(x[:, 1]) < 1e-9)
            y = replay(clock, {20: (22, clock[2][20] + 0.5)}, 12, 100, strict)
            self.assertGreater(y[8, 1], 0)
            self.assertTrue(np.all(y[:, 1] >= x[:, 1] - 1e-8))
