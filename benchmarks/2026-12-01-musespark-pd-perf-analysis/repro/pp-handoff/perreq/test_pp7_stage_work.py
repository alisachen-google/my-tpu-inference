"""Check the PP timing identity, row matching and displacement accounting."""

import tempfile
from pathlib import Path
import unittest
import numpy as np

from pp7_stage_times import owner_check
from pp7_stage_work import integrate, breakdown
from pp7_neighbor_cost import ends, critical
from pp7_urgent import follow, costs, recovery
from pp7_page_cost import shrink
from pp_share_padding import model


def cadence(n=52):
    v = np.zeros((n, 8, 4))
    for i in range(n):
        for j in range(8):
            prev = v[i - 1, j, 2] if i else 0
            dep = v[i, j - 1, 2] if j else 0 if i < 12 else v[i - 12, 7, 2]
            host = i * 0.08 + j * 0.005
            start = max(prev, dep, host) + 0.003
            v[i, j] = [host, start, start + 0.04 + 0.05 * ((i + j) % 4 == 2), prev]
    return v


class StageTests(unittest.TestCase):
    def test_areas(self):
        v = np.array([1.0, 1.2, 1.5, 3.0])
        s, e = np.array([0.1, 1.15, 1.5, 3]), np.array([1.1, 1.4, 1.5, 4])
        out = integrate({"x": (s, e)}, v, np.array([0.5, 1.0, 2.0]))
        np.testing.assert_allclose(out["x"], [0.05, 0.225, 0, 0])

    def test_sum_and_registration(self):
        v = cadence()
        launch = v[:, 0, 0]
        spans = breakdown(v, launch, np.arange(len(v)), launch)
        np.testing.assert_allclose(
            sum(b - a for a, b in spans.values()), v[:, -1, 2] - launch
        )
        self.assertEqual(len(spans), 33)
        self.assertTrue(np.all(spans["earlier"][0] == launch))
        v[5, 3, 1] = 0.0
        with self.assertRaises(AssertionError):
            breakdown(v, launch, np.arange(len(v)), launch)

    def test_ambiguous_and_partial(self):
        x = np.zeros((4, 12))
        x[:, 7] = [500, 512, 257, 450]
        a = np.zeros((4, 10))
        a[0, 1] = 1
        o = np.array(
            [
                [0, 0, 256, 1],
                [1, 256, 244, 1],
                [0, 0, 512, 2],
                [0, 0, 512, 3],
                [0, 0, 450, -1],
            ]
        )
        with tempfile.TemporaryDirectory() as d:
            np.savez(Path(d) / "e.rows.npz", owners=o)
            z = owner_check(dict(x=x, ages=a), Path(d), "e")
            self.assertEqual(z[:, 2].tolist(), [1, 2, 0, 1])
            keys = {j: [tuple(q[1:]) for q in o if q[0] == j] for j in (0, 1)}
            end, steps = ends(keys, x, a, z[:, 2] == 1)
            self.assertEqual(end, {1: 500, -1: 450})
            self.assertEqual(steps[1], (0, 1))

    def test_unedited_trajectory(self):
        v = cadence()
        for i in range(12, 27):
            np.testing.assert_allclose(critical(v, i, [1, 1]), 0, atol=1e-7)
            t, drift = follow(costs(v), np.zeros(8), i, 1.0, 0.0)
            self.assertAlmostEqual(t, 0.0)
            np.testing.assert_allclose(drift, 0, atol=1e-6)

    def test_different_gap_assumptions(self):
        v = cadence()
        for i in range(12, 27):
            fixed, free = recovery(costs(v), i, 0.45, 0.85)
            self.assertTrue((free >= -1e-8).all())
            self.assertTrue((free <= fixed + 1e-8).all())

    def test_bucket_page(self):
        c = model(dict(ladder=np.arange(1, 9) * 12.0 + 15.0, slope=1.0e-7))
        for w in range(1, 1024):
            delta, _ = shrink(c, 0, 2048, [(0, w, 1)], 5000)
            self.assertEqual(delta, ((w + 255) // 256) * 256 if w <= 768 else 0)
            self.assertEqual(shrink(c, 0, 1024, [(0, w, 1)], 5000), (0, False))
        self.assertEqual(shrink(c, 0, 2048, [(0, 1024, 1)], 5000), (0, False))


if __name__ == "__main__":
    unittest.main()
