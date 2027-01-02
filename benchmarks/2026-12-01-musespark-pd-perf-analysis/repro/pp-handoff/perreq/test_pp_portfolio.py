"""Local checks for the January 2 report. Run from this script's directory."""
import io
import unittest

from pp_portfolio import dominates, interpolate, local_front


class FrontTest(unittest.TestCase):
    def test_interpolation(self):
        pts = [(100, 200), (125, 150), (200, 120)]
        self.assertEqual([interpolate(pts, x) for x in (99, 100, 125, 150, 200, 201)],
                         [None, 200, 150, 140, 120, None])

    def test_cost_and_ties(self):
        a = dict(cluster="west", job="a", p90=300, total=100, active=12,
                 reserved=16, output=10, name="a", revision="test")
        self.assertFalse(dominates(a, a))
        b = dict(a, job="b", p90=301)
        c = dict(a, job="c", cluster="other")
        d = dict(a, job="d", total=110, p90=250)
        front = local_front([a, b, c, d], [(300, 500), (400, 400)])
        self.assertEqual([x["job"] for x in front], ["b", "c", "d"])
        self.assertIsNone(front[-1]["target_active"])
        self.assertAlmostEqual(front[0]["reserved_million_per_usd"],
                               .75 * front[0]["active_million_per_usd"])


class EventTest(unittest.TestCase):
    def setUp(self):
        try:
            import pp_busy_ranks as busy
        except ModuleNotFoundError as exc:
            if exc.name in ("orjson", "numpy"):
                self.skipTest(f"requires {exc.name}")
            raise
        self.busy = busy

    def test_union_and_seconds(self):
        b = self.busy
        rows = b.np.array([[500000, 2000000], [800000, 900000],
                           [250000, 500000], [2125000, 2625000]])
        x = b.union(rows)
        self.assertAlmostEqual(b.seconds(x), 2.25)
        b.np.testing.assert_allclose(b.series(x, 0, 3), [.75, 1., .5])

    def test_nested_array_boundaries(self):
        b = self.busy
        raw = b'[{"note":"},{","nested":[{},{}]},{"event":2},{"event":3}]'
        for size in (1, 5, 10, 64):
            got = [x for batch in b.pieces(io.BytesIO(raw), size) for x in batch]
            self.assertEqual(got, b.orjson.loads(raw))
        with self.assertRaises(ValueError):
            list(b.pieces(io.BytesIO(raw[:-1]), 8))


if __name__ == "__main__":
    unittest.main()
