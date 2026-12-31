import unittest

from pp_wire_cost import profile, stats, summarize, utc_us

M = "tt_jit_mul"
F = "muse_spark_L1219_split2_fwd"
U = "unquant_L3_split7_fwd"


class TestWire(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(
            utc_us("2027-01-01T00:00:00Z") - utc_us("2026-12-31T23:59:59Z"), 10**6
        )
        with self.assertRaises(ValueError):
            utc_us("2026-12-31 21:13")
        with self.assertRaises(ValueError):
            profile([], 1, 1, "")
        self.assertEqual(stats(list(range(1, 21)))["p95_us"], 19)

    def test_sort_and_edges(self):
        a = summarize(
            [
                (16, 2, M),
                (3, 1, F),
                (4, 3, M),
                (7, 4, M),
                (2, 1, M),
                (12, 2, F),
                (14, 2, U),
            ]
        )
        self.assertEqual(a["intervals_by_count"], {2: 1, 0: 1})
        self.assertEqual(a["positions"][2][1]["median_us"], 4)
        self.assertEqual(a["between"]["median_us"], 4)
        self.assertEqual(a["unpaired_multiplies"], 2)

    def test_overlap(self):
        for m in [[(1, 2, M)], [(3, 6, M)], [(2, 3, M), (4, 1, M)]]:
            a = summarize([(0, 2, F), *m, (8, 2, U)])
            self.assertEqual(a["overlap_intervals"], 1)
            self.assertEqual(a["positions"], {})

    def test_complete_and_selected_only(self):
        es = [dict(pid="foo-0-0-r", ph="M", name="process_name")]
        for pid in ("foo-0-0-r", "foo-0-1-r"):
            for t, op in [(0, F), (2, U), (4, M), (6, F), (8, M), (10, F)]:
                es.append(dict(pid=pid, tid=1, name=op, ph="X", ts=t, dur=2))
            es.append(
                dict(
                    pid=pid,
                    tid=1,
                    name="thread_name",
                    ph="M",
                    args=dict(name="tpu-execution:0_TC0"),
                )
            )
        (row,) = profile(es, 1, 11, "-0-0-")
        self.assertEqual(row["intervals_by_count"], {1: 1})
        self.assertEqual(row["unpaired_multiplies"], 1)
        with self.assertRaises(ValueError):
            profile(es, 1, 11, "none")


if __name__ == "__main__":
    unittest.main()
