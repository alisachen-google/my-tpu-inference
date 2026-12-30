import unittest

from pp_shape43 import align, summarize


def fixture():
    # Warmup P0 program with no batch summary, then two scored calls.
    fwd = [(4.0, 6.0, 0), (11.0, 13.0, 2), (12.0, 16.0, 4)]
    return {
        "R": [1, 2],
        "ORDER": ["a", "b"],
        "F": {"a": fwd},
        "BL": [(11, 80, 0), (12, 257, 5)],
        "prev": {"a": {1: 6, 2: 13}, "b": {1: 9, 2: 15}},
        "al": {
            "a": dict(enumerate(fwd)),
            "b": {1: (11, 15, 2), 2: (15, 18, 4)},
        },
    }, [(1, 80, 12, 8, 4), (3, 257, 0, 0, 0)]


class StageSizeTest(unittest.TestCase):
    def test_queued(self):
        g, rows = fixture()
        a, b = align(g, rows, 128)
        self.assertEqual(a, (128, 1, 80, 12, 0, 2, 4))
        self.assertEqual(b, (384, 3, 257, 0, 5, 3, 5))
        table = {d["group"]: d for d in summarize([a, b], 128, 384)}
        self.assertEqual(table["all"]["p0_s"], 5)
        self.assertEqual(table["partial"]["p0_s_pct"], 40)
        self.assertEqual(table["backlog_large"]["padding"], 127)
        self.assertEqual(table["packed"]["tokens"], 257)
        self.assertNotIn("partial_half", table)

    def test_skip_late_report(self):
        g, rows = fixture()
        g["BL"][1] = (22, 257, 5)
        self.assertEqual(len(align(g, rows, 128)), 1)

    def test_dropped_batch(self):
        g, rows = fixture()
        with self.assertRaises(ValueError):
            align(g, rows[1:], 128)

    def test_wrong_bucket(self):
        g, rows = fixture()
        g["F"]["a"][2] = (12.0, 16.0, 2)
        with self.assertRaises(ValueError):
            align(g, rows, 128)

    def test_wrong_cache_sum(self):
        g, rows = fixture()
        rows[0] = (1, 80, 12, 9, 4)
        with self.assertRaises(ValueError):
            align(g, rows, 128)


if __name__ == "__main__":
    unittest.main()
