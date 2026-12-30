import unittest

from pp_shape43 import align, batch_details, summarize, summary_shift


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
    def test_joined_records(self):
        row = (
            "[2026-12-30 00:01:20 PP0 PID1] Prefill batch, "
            "#new-seq: 2, #new-token: 129, #cached-token: 16, "
            "#hbm-hit-token: 11, #host-hit-token: 5, #queue-req: 7"
        )
        data = list(batch_details([row, "{}" + row + row, row.replace("PP0", "PP1")]))
        self.assertEqual([x[2] for x in data], [True, False, False])
        self.assertEqual(data[1][:2], ((80, 129, 7), (2, 129, 16, 11, 5)))
        with self.assertRaises(ValueError):
            list(batch_details([row[:-1] + row]))

    def test_unmatched_last_record(self):
        sizes = [1, 3, 3, 2, 1, 2, 3, 1] * 30
        forward = [(i, i + 0.1, n + 1) for i, n in enumerate(sizes)]
        batches = [(i, n * 128, 0) for i, n in enumerate(sizes)]
        window = range(5, len(sizes) - 5)
        self.assertEqual(summary_shift(forward, batches, window, 128), 0)
        self.assertEqual(summary_shift(forward, batches[:-1], window, 128), 0)
        self.assertEqual(summary_shift(forward[:-1], batches, window, 128), 0)
        broken = batches[:64] + batches[65:]
        with self.assertRaises(ValueError):
            summary_shift(forward, broken, window, 128)
        distant = [(t + 20, n, q) for t, n, q in batches[:-1]]
        with self.assertRaises(ValueError):
            summary_shift(forward, distant, window, 128)

    def test_ambiguous_adjacent_offsets(self):
        # Both neighbors see identical complete groups of programs.
        sizes = [1, 3, 3, 2, 1, 2, 3, 1] * 100
        forward = [(i, i + 0.1, n) for i, n in enumerate(sizes)]
        batches = [(i, 128 * n, 0) for i, n in enumerate(sizes)]
        indices = list(range(1, len(sizes) - 1, 3))
        for i in indices:
            batches[i - 1] = batches[i + 1] = batches[i]
            batches[i] = (i, 128, 0)
        with self.assertRaises(ValueError):
            summary_shift(forward, batches, indices, 128)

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
