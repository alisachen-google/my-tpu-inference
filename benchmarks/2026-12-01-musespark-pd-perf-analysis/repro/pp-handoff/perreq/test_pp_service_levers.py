"""Numerical checks for the D slot handoff sensitivity."""

import unittest
import numpy as np
from pp_service_levers import bands, cycle, gates, prefirst
from pp_feedback_gates import construct
from pp_feedback_decode import exercise
from pp_client_barriers import plan
from pp_serve_clock import work, fit
from pathlib import Path
from tempfile import TemporaryDirectory


def toy():
    x = np.zeros((5, 15))
    x[:, 1] = np.arange(5) / 5.0
    x[:, 2] = x[:, 1]
    x[:, 3] = [1, 2, 4.02, 5.05, 10]
    x[:, 4] = [4, 5, 7, 7.05, 12]
    x[:, 5] = 40
    x[:, 10] = [0.2, 0.5, 2.5, 3.0, 7]
    x[:, 11] = 1
    x[:, 14] = np.arange(5)
    return x


def run(x, policy, scale=1.0):
    y, g, count = gates(x, x[:, 0], 2, policy)
    p = plan(x, list(range(len(x))), "barrier")
    table = {1: ([0, 40], [1.0, 1.0], [32, 32]), 2: ([0, 80], [1.0, 1.0], [32, 32])}
    w = work(x[:, 3], x[:, 4], x[:, 5], table)[0]
    return count, exercise(y, w * scale, table, p, x[:, 0], 2, gates=g, replicas=1)


class Handoff(unittest.TestCase):
    def test_link_only_when_the_last_slot_is_reused(self):
        x = toy()
        g = construct(x, x[:, 0], 2)
        self.assertEqual(g.after, [-1, -1, 0, 1, -1])
        self.assertEqual(g.children, [[2], [3], [], [], []])
        np.testing.assert_allclose(g.turn, [0, 0, 0.02, 0.05, 0])
        np.testing.assert_allclose(g.reclaim, [0, 0, 1.47, 2.0, 0])

    def test_no_earlier_than_pp_end(self):
        x = toy()
        y, g, k = gates(x, x[:, 0], 2, "lane")
        self.assertEqual(k, 2)
        np.testing.assert_allclose(y[:, 3], [1, 2, 2.55, 3.05, 10])
        self.assertEqual(g.reclaim, [0] * len(x))
        self.assertTrue(np.all(y[:, 3] >= x[:, 10]))
        self.assertTrue(np.all(prefirst(y, "upto", 0.5)[:, 3] >= x[:, 2]))
        self.assertTrue(np.all(prefirst(y, "after", 0.9)[:, 3] >= x[:, 10]))

    def test_strict_filters_missing_or_late(self):
        x = toy()
        x[2, 11] = 0
        x[3, 10] = 5.6
        y, g, n = gates(x, x[:, 0], 2, "lane")
        self.assertEqual(n, 0)
        np.testing.assert_allclose(y, x)

    def test_calibration_and_both_gate_directions(self):
        x = toy()
        k, out = run(x, "lane")
        self.assertEqual(k, 2)
        np.testing.assert_allclose(out[3], x[:, 4])
        _, out = run(x, "lane", 0.9)
        np.testing.assert_allclose(out[2], [1, 2, 3.72, 4.75, 10])
        _, out = run(x, "lane", 0.2)
        np.testing.assert_allclose(out[2], [1, 2, 2.55, 3.05, 10])
        _, out = run(x, "lane", 1.1)
        np.testing.assert_allclose(out[2], [1, 2, 4.32, 5.35, 10])

    def test_ingress_after_lane_release(self):
        x = toy()
        x[2, 1:3] = 4.0
        x[2, 10] = 4.01
        x[2, 3:5] = [4.15, 7.0]
        x[3, 1:3] = 4.2
        x[3, 10] = 4.4
        x[4, 1:3] = 5.1
        _, out = run(x, "lane")
        np.testing.assert_allclose(out[3], x[:, 4])

    def test_mobile_is_not_a_frozen_order(self):
        x = toy()
        _, z = run(x, "mobile")
        self.assertAlmostEqual(z[2][2], 4.0)
        self.assertAlmostEqual(z[2][3], 5.0)

    def test_filter_numbered_row_only_and_recompute_medians(self):
        a = []
        for n in [1, 2]:
            for tok in [5000, 200000]:
                for i in range(35):
                    a.append([0, i, n, tok, 12 + n, 10 + n, 1.5, 0.5])
        a = np.array(a)
        table = fit(a)
        with TemporaryDirectory() as tmp:
            np.save(Path(tmp) / "a.stable.npy", a)
            b = bands(Path(tmp), "a", table)
        c = cycle(table, b, "target", 0.1, 2)
        self.assertEqual(c[1], table[1])
        np.testing.assert_allclose(c[2][1], [0.0128, 0.0128])
        np.testing.assert_allclose(
            cycle(table, b, "draft", 0.1, 0)[2][1], [0.01385, 0.01385]
        )
        np.testing.assert_allclose(table[2][1], [0.014, 0.014])


if __name__ == "__main__":
    unittest.main()
