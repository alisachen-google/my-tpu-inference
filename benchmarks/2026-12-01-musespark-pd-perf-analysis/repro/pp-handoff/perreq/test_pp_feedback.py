"""Unit and invariant tests for the offline policy and receiving-slot screens."""

import unittest
import numpy as np
from pp_extra_flow import ends
from pp_extra_direct import advance, earlier
from pp_extra_pressure import since
from pp_feedback_active import ledger
from pp_feedback_route import Charge, RestoreOrder


class TestReservation(unittest.TestCase):
    def test_credit(self):
        starts = np.array([1.0, 2.0, 0.0, 5.0])
        ends_at = np.array([6.0, 4.0, 2.0, 5.0])
        np.testing.assert_array_equal(advance(starts, ends_at, 0), 0.0)
        np.testing.assert_array_equal(advance(starts, ends_at, 1), [2.0, 2.0, 2.0, 0.0])
        np.testing.assert_array_equal(advance(starts, ends_at, 4), ends_at - starts)
        with self.assertRaises(ValueError):
            advance(ends_at, starts, 3)

    def test_simultaneous_and_seat_bounds(self):
        rng = np.random.default_rng(12)
        for n in [1, 17, 100]:
            lower = rng.integers(0, 30, n).astype(float)
            offer = lower + rng.integers(0, 30, n)
            last = np.zeros(n)
            for k in (1, 2, 3, 4, 8, 16):
                change = advance(lower, offer, k)
                self.assertTrue(np.all(change >= last))
                self.assertTrue(np.all(change <= offer - lower))
                last = change
                ticks = np.arange(0, 61, dtype=float) + 0.5
                busy = ledger(ticks, offer - change, offer, np.ones(n))
                self.assertLessEqual(busy.max(), k)

    def test_pressure_order(self):
        # time, running, prealloc, transfer, ready, reserved statistic
        q = np.array(
            [
                [3, 1, 1, 3, 0, 0],
                [4, 2, 1, 3, 0, 0],
                [6, 1, 0, 3, 0, 0],
                [7, 2, 1, 1, 1, 0],
            ]
        )
        starts = np.array([1.0, 3.0, 3.01, 5.0, 8.0])
        stop = np.array([2.0, 5.0, 6.0, 8.0, 9.0])
        np.testing.assert_array_equal(
            earlier(starts, stop, q, 4, True), [2, 3, 6, 7, 9]
        )
        np.testing.assert_array_equal(
            earlier(starts, stop, q, 4, False), [2, 3, 4, 7, 9]
        )
        np.testing.assert_array_equal(
            since(np.array([3.0, 4.0, 5.0]), q[:, 0], q[:, 2] > 0), [np.inf, 1.0, 1.0]
        )

    def test_no_pp_shift_when_an_earlier_stage_still_binds(self):
        n = 65
        x = np.empty((n, 8, 4))
        # stage 0 is continuously busy at unit service, so removing the
        # release constraint of the last 16 batches cannot advance any.
        t = np.arange(n)[:, None] + np.arange(8)[None, :]
        x[:, :, 0] = x[:, :, 1] = x[:, :, 3] = t
        x[:, :, 2] = t + 1
        gate = t[:, 0].astype(float)
        col = gate.copy()
        col[-16:] -= 1
        y = ends(x, gate, np.column_stack((gate, col)), 12)
        np.testing.assert_array_equal(y, 0.0)

    def test_pp_release_barrier(self):
        n = 65
        x = np.empty((n, 8, 4))
        t = np.arange(n)[:, None] * 2 + np.arange(8)[None, :]
        x[:, :, 0] = x[:, :, 1] = t
        x[:, :, 2] = t + 1
        x[:, :, 3] = t - 1
        gate = t[:, 0].astype(float)
        col = gate.copy()
        col[45] -= 0.4
        y = ends(x, gate, np.column_stack((gate, col)), 12)
        self.assertAlmostEqual(y[45, 1], 0.4)
        self.assertAlmostEqual(y[:, 1].sum(), 0.4)


class TestLoad(unittest.TestCase):
    def test_exact_time_not_counted(self):
        values = ledger(
            np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
            np.array([1.0, 2.0]),
            np.array([4.0, 3.0]),
            np.array([10.0, 23.0]),
        )
        np.testing.assert_equal(values, [0, 0, 10, 33, 10, 0])
        self.assertEqual(RestoreOrder().sample(["b", "a"], 2), ["b", "a"])

    def test_sign_lag_clip_and_retirement(self):
        table = np.array([[20.0, 40.0, 100.0, 300.0]])
        for a, b in [(0, 1), (1, 0)]:
            h = Charge(table, 1.0, 1.0)
            h.reroute(-1, a, b, 10.0)
            h.reroute(0, a, a, 10.0)
            self.assertEqual(len(h.effects), 0)
            h.reroute(0, a, b, 10.0)
            s = a - b

            def shift(now):
                return h.effective(now, (10000.0, 10000.0), (1000.0, 1000.0))

            self.assertEqual(shift(21), 0.0)
            self.assertEqual(shift(22), 300 * s)
            self.assertEqual(shift(41), 300 * s)
            self.assertEqual(shift(42), 9000 * s)
            self.assertEqual(h.clips, 1)
            self.assertEqual(shift(102), 0.0)
            self.assertEqual(h.balance, 0.0)

    def test_negative_residual_never_grows(self):
        h = Charge(np.array([[20.0, 40.0, 100.0, 200.0]]), 0.5, 0.0)
        h.reroute(0, 0, 1, 10.0)
        self.assertEqual(h.effective(25.0, (1.0, 10.0), (5.0, 3.0)), 0.0)
        self.assertEqual(h.residual, 1)


if __name__ == "__main__":
    unittest.main()
