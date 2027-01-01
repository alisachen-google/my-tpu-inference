"""Small numerical and causality checks for the fixed-work screen."""

import unittest

import numpy as np

from pp_serve_clock import fit, service, work
from pp_serve_events import release, run, schedule, stats, sticky
from pp_serve_order import partition
from pp_serve_order import schedule as order
from pp_serve_pipeline import offered, propagate

P = {1: ([10.0, 100.0], [1.0, 1.0], [32, 32]), 2: ([10.0, 200.0], [2.0, 2.0], [32, 32])}


def row(src, first, stop, p=20, rate=1.0, sid=0):
    return [0, src, src, first, stop, p, 12, p, rate, 2, -1.0, 0, 0, 0, sid]


def stages(n=80):
    rng = np.random.default_rng(1091)
    v = np.zeros((n, 8, 4))
    boot = np.arange(n) * 0.18
    for i in range(n):
        t = max(boot[i], v[i - 12, 7, 2] if i >= 12 else 0.0)
        for d in range(8):
            last = v[i - 1, d, 2] if i else 0.0
            r = max(last, t) + 0.02
            t = r + rng.uniform(0.03, 0.85)
            v[i, d] = r - 0.01, r, t, last
    return v, boot


class ClockTests(unittest.TestCase):
    def test_mixed_work(self):
        a = np.array([0.0, 2.0, 8.0])
        w, clip, t, m = work(a, np.array([5.0, 7.0, 8.0]), np.array([21, 22, 23]), P)
        np.testing.assert_allclose(w, [3.5, 3.5, 0.0])
        self.assertEqual((clip, t, m), (0.0, 7.0, 2))

    def test_profiles(self):
        obs = np.array(
            [
                [0, 0, 1, 10, 12],
                [0, 0, 1, 11, 2],
                [0, 0, 1, 32, 3],
                [0, 0, 1, 35, 5],
                [0, 0, 1, 90, 400],
            ]
        )
        a = fit(obs, 30, 2)
        self.assertEqual(a[1][2], [2, 2])
        self.assertEqual(service(a, 1, 100), (0.004, True))
        self.assertEqual(service(a, 1, 10.5), (0.007, False))
        self.assertAlmostEqual(service(a, 1, 22.0)[0], 0.0055)

    def test_different_step_and_queues(self):
        o, a, b, t, c, r = schedule(
            [0.0, 1.0, 1.0], [10] * 3, [2.0, 1.0, 2.0], [0, 1, 2], P, 2
        )
        self.assertEqual(a, {0: 0.0, 1: 1.0, 2: 3.0})
        self.assertEqual(b, {0: 3.0, 1: 3.0, 2: 5.0})
        self.assertEqual(o, [0, 1, 2])
        np.testing.assert_allclose(r, [0.0, 3.0, 2.0])
        self.assertEqual((t, c), (5.0, 0.0))

    def test_no_overtake_on_budget(self):
        _, a, b, *_ = schedule(
            [0.0, 0.0, 0.0], [80, 40, 5], [2.0, 2.0, 2.0], [0, 1, 2], P, 2, 1, 100
        )
        self.assertEqual(a[1], b[0])
        self.assertEqual(a[2], b[0])
        self.assertEqual(b[2], 6.0)

    def test_exact_replay_and_nonspan(self):
        x = np.array([row(0, 0, 4), row(1, 1, 3), row(1, 2, 2, rate=0)])
        w = work(x[:, 3], x[:, 4], x[:, 5], P)[0]
        result = run(x, w, P, x[:, 0], 2)
        np.testing.assert_allclose(np.array(result[:2]), x[:, 3:5].T)
        self.assertEqual(stats(x, w, result)["demand_at_p90"], 1.0)
        self.assertEqual(stats(x, w, result)["fixed_total_per_chip"], 3.0)

    def test_empty_release_boundary(self):
        w = work(np.array([0.0, 1.0]), np.array([1.0, 2.0]), np.array([20, 30]), P)[0]
        np.testing.assert_equal(w, [1.0, 1.0])

    def test_no_future_decision(self):
        x = np.array(
            [
                row(0, 1, 15),
                row(1, 2, 16, sid=1),
                row(3, 4, 9, sid=2),
                row(7, 8, 12, sid=1),
            ]
        )
        a = sticky(x, 2)
        self.assertEqual(a[0], 0)
        self.assertEqual(a[1], a[-1])
        x[:, 6] = [80, 30, 50, 99]
        x[1, 4] = 90.0
        np.testing.assert_equal(sticky(x, 2), a)

    def test_lead_requires_strict_link(self):
        x = np.array([row(1, 4, 8), row(2, 6, 12)])
        x[0, 10:12] = [3, 1]
        np.testing.assert_allclose(release(x, 1, 90)[0], [3.0, 6.0])
        np.testing.assert_allclose(release(x, 2, 90)[0], [1.5, 3.0])

    def test_random_inverse(self):
        rng = np.random.default_rng(72)
        weights = rng.uniform(0.01, 44, 100)
        lens = rng.integers(1, 230, 100)
        request = np.sort(rng.uniform(0, 50, 100))
        table = {n: ([1.0, 300.0], [0.12 * n, 0.17 * n], [30, 30]) for n in range(1, 6)}
        for cap in range(1, 6):
            seq = list(range(100))
            _, a, b, *_ = schedule(request, lens, weights, seq, table, cap)
            z = work(
                np.array([a[j] for j in seq]),
                np.array([b[j] for j in seq]),
                lens,
                table,
            )[0]
            np.testing.assert_allclose(z, weights, atol=1e-8)

    def test_flow_identity(self):
        v, b = stages()
        y = propagate(
            v, b, [(1.0, 12, 1.0, 1.0), (1.0, 16, 1.0, 1.0), (1.0, 12, 0.5, 1.0)]
        )
        np.testing.assert_allclose(v[:, 7, 2], y[:, 0])
        self.assertTrue(np.all(y[:, 1:] <= y[:, 0, None] + 1e-7))

    def test_arrival_clock(self):
        x = np.array([row(1, 4, 8), row(2, 6, 12)])
        x[0, 10:12] = [3, 1]
        c = offered(x, np.array([3.0]), 2.0, "rescaled")
        np.testing.assert_allclose(c[:, 3], [3.5, 3.0])
        np.testing.assert_allclose(c[:, 4] - c[:, 3], [4.0, 6.0])

    def test_keep_chains(self):
        y = np.array([row(1, 3, 6)])
        y[0, 11:14] = [1, 1, 2]
        q = np.zeros((5, 10))
        q[:, 2] = 30
        q[:, 9] = 1024
        r = {
            "x": q,
            "owners": np.array([[i, 0, 30, k] for i, k in enumerate([5, -8, 7, 7, 1])]),
            "slope": 0.02,
            "ladder": np.array([1]),
        }
        edges, good, _ = partition(r, y, np.ones(5, dtype=bool))
        np.testing.assert_equal(edges, [0, 1, 4, 5])
        self.assertTrue(np.all(good))

    def test_order_no_future_inference(self):
        v, b = stages()
        base = order(
            v,
            b,
            np.arange(81),
            np.ones(80, dtype=bool),
            np.arange(80.0),
            12,
            1.0,
            "ref",
            8,
        )
        fixed = order(
            v,
            b,
            np.arange(81),
            np.zeros(80, dtype=bool),
            np.arange(80.0),
            12,
            1.0,
            "far",
            8,
        )
        self.assertEqual(base["moved"], fixed["moved"])
        self.assertAlmostEqual(fixed["finish_s"], v[-1, -1, 2])


if __name__ == "__main__":
    unittest.main()
