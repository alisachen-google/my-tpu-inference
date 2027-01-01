"""Focused checks for counterfactual two-decoder screens."""

import unittest

import numpy as np

from pp_peer_carry import choose, exposure, reroute
from pp_peer_queues import Limit, place
from pp_peer_screen import before, candidates


class Counterfactual(unittest.TestCase):
    def test_bound(self):
        q = Limit(3)
        for x in (7.0, 16.0, 12.0, 1.0, 14.0):
            q.add(x)
        self.assertEqual(q.after(), 12.0)
        with self.assertRaises(ValueError):
            Limit(0)

    def test_arrivals_and_tie(self):
        q = np.array([[0, 1], [0, 4], [0, 8]])
        keep, values = before(q, np.array([1.0, 4.0, 6.0, 400008.0, 500010.0]))
        np.testing.assert_equal(keep, [0, 1, 1, 1, 0])
        np.testing.assert_equal(values[1:, 1], [1, 4, 8, 8])

    def test_modes(self):
        self.assertFalse(choose(2.0e6, 1.6e6, 0, 200, "default"))
        self.assertFalse(choose(2.5e6, 2.0e6, 0, 200, "default"))
        self.assertTrue(choose(3.0e6, 2.1e6, 0, 60, "default"))
        self.assertFalse(choose(3.0e6, 2.1e6, 0, 59, "default"))
        self.assertTrue(choose(3.0e6, 2.1e6, 350000, 60, "increment"))
        self.assertFalse(choose(3.0e6, 2.1e6, 350000, 60, "price145"))
        self.assertTrue(choose(3.0e6, 2.1e6, 0, 60, "price145"))

    def test_raw_floor(self):
        # The observed home load meets the floor even though the residual would not.
        self.assertTrue(choose(1e6, 3e5, 2e5, 60, "increment"))
        self.assertFalse(choose(1e6 - 1, 2e5, 2e5, 60, "increment"))
        self.assertFalse(choose(1e6, 3e5, 2e5 + 1, 60, "increment"))
        self.assertFalse(choose(2.7e6, 2e6, 2e5, 60, "increment"))
        self.assertTrue(choose(2.7e6 + 1, 2e6, 2e5, 60, "increment"))

    def test_gate_mask(self):
        rng = np.random.default_rng(27)
        n = 3000
        a = rng.uniform(0.0, 8.0e6, n)
        b = rng.uniform(0.0, 8.0e6, n)
        p = rng.uniform(0.0, 1.0e6, n)
        c = rng.uniform(0.0, 1.0e6, n)
        age = rng.uniform(0.0, 120.0, n)
        sample = lambda mode: np.array(
            [
                choose(x, y, min(prompt, reuse), s, mode)
                for x, y, prompt, reuse, s in zip(a, b, p, c, age, strict=True)
            ]
        )
        move = sample("default")
        r = dict(
            old=a,
            new=b,
            age=age,
            p=p,
            recent=c,
            policy=move.astype(int),
            admit=np.zeros(n),
        )
        taken = dict(candidates(r))
        for mode in ("price145", "increment", "ratio130", "ratio150", "self"):
            field = "self_live" if mode == "self" else mode
            np.testing.assert_equal(taken[field], move & ~sample(mode))

    def test_carry(self):
        d = dict(
            routes=[
                [0, 0, -1, -1, -1, -1],
                [1, 1.0e6, 1, 3.0e6, 2.1e6, 86400.0],
                [1, 5.0e6, 0, 2.0e6, 1.9e6, 4.0],
            ]
        )
        a = np.array([0, 350000, 200000])
        y = dict(start=np.array([1.0, 2.0, 3.0]), sid=np.ones(3), p=a, recent=a)
        base, flips = reroute(d, y, "default")
        np.testing.assert_equal(base, [0, 1, 1])
        np.testing.assert_equal(flips, [0, 1, 0])
        trial, flips = reroute(d, y, "price145")
        np.testing.assert_equal(trial, [0, 0, 0])
        self.assertEqual(flips.sum(), 0)

    def test_session_delay(self):
        d = dict(
            rows=[
                [0.0, 1.0e6, 4.0e6],
                [0.0, 2.0e6, 3.0e6],
                [3.5e6, 5.0e6, 6.0e6],
                [4.1e6, 4.2e6, 4.2e6],
            ]
        )
        y = dict(start=np.array([0.0, 0.5e6, 3.5e6, 4.1e6]), sid=np.array([0, 1, 1, 2]))
        orders = [np.array([0, 1]), np.array([2, 3])]
        plan, delay = place(d, y, orders, 1, extra=1)
        self.assertEqual(delay[0, 1], 0.0)
        self.assertEqual(delay[1, 1], 2.0)
        self.assertEqual(delay[2, 1], 2.0)
        self.assertEqual(delay[3, 1], 0.0)
        self.assertEqual(exposure(plan[:2, 1], plan[:2, 2], 1), 0.0)

    def test_randomized_occupancy(self):
        rng = np.random.default_rng(12)
        n = 1200
        a = np.sort(rng.uniform(1.0, 80.0, n)) * 1.0e6
        b = a + rng.exponential(1.0, n) * 1.0e6
        c = b + rng.exponential(0.6, n) * 1.0e6
        d = dict(rows=list(zip(a, b, c)))
        y = dict(start=a - 1, sid=rng.integers(0, 100, n))
        rank = rng.integers(0, 2, n)
        order = [np.flatnonzero(rank == r) for r in (0, 1)]
        for extra in (0, 2, 16):
            for prop in (True, False):
                for keep in (True, False):
                    out, _ = place(d, y, order, 4, extra, prop, keep)
                    for ix in order:
                        start, ft, end = out[ix].T
                        self.assertEqual(exposure(ft, end, 4), 0.0)
                        self.assertEqual(exposure(start, end, 4 + extra), 0.0)
                    self.assertTrue((out >= np.array(d["rows"]) - 1e-6).all())


if __name__ == "__main__":
    unittest.main()
