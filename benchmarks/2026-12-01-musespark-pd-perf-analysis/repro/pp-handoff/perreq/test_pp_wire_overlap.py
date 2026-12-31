import unittest
from pp_wire_overlap import intervals, measure, portions

F = "muse_spark_L42_split3_fwd"


class TestSend(unittest.TestCase):
    def test_portions(self):
        self.assertEqual(portions((2, 8), 4, 5), (2, 1, 3))
        self.assertEqual(portions((2, 8), 1, 2), (0, 0, 6))
        self.assertEqual(portions((2, 8), 9, 10), (6, 0, 0))
        with self.assertRaises(ValueError):
            portions((8, 2), 1, 2)

    def test_two_parts(self):
        run = [(0, 0, 2, F), (2, 2, 3, "mul"), (2, 3, 4, "mul"), (4, 4, 5, F)]
        stage0 = intervals(run, [1, 1], 0, 2)
        self.assertEqual(stage0[0][-1], [(2, 3), (3, 4)])
        self.assertEqual(stage0[1][1], [])
        stage7 = intervals(run, [1, 1], 7, 2)
        self.assertEqual(stage7[1][1], [(2, 3), (3, 4)])
        self.assertEqual(stage7[0][-1], [])
        self.assertEqual(intervals(run, [1, 1], 4, 2)[0][-1], [])
        stage4 = intervals(run, [1, 1], 4, 1)
        self.assertEqual(stage4[0][-1], [(2, 3)])
        self.assertEqual(stage4[1][1], [(3, 4)])

    def test_bad_alignment(self):
        for run in [[(0, 0, 3, F), (1, 1, 2, F)], [(0, 0, 3, F)]]:
            with self.assertRaises(ValueError):
                intervals(run, [1, 1], 0, 2)
        with self.assertRaises(ValueError):
            intervals([(0, 0, 3, F)], [2], 0, 2)
        with self.assertRaises(ValueError):
            measure([], [], [], 0, 8)

    def test_matches(self):
        source = [((1, 3, 6, F), [], [(6, 7), (8, 9)])]
        dest = [((2, 12, 13, F), [(2, 10), (11, 12)], [])]
        out = measure(source, dest, source, 1, 13)
        self.assertEqual(
            (out["n"], out["missing"], out["rx_before_tx_finished"]), (1, 0, 0)
        )
        self.assertEqual(out["seconds"]["upstream_pending"], 4)
        self.assertEqual(out["seconds"]["before_upstream_start"], 1)
        self.assertEqual(out["seconds"]["later_rx"], 1)
        self.assertEqual(out["seconds"]["send_ops"], 2)
        self.assertEqual(out["seconds"]["remaining"], 1)
        with self.assertRaises(ValueError):
            measure(source, dest, source, 1, 12)


if __name__ == "__main__":
    unittest.main()
