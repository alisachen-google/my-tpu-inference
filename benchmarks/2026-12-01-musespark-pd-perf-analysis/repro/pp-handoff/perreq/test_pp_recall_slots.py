"""Small synthetic clocks for the recall exposure and phase screens."""

import unittest

import numpy as np
from pp_recall_slots import summarize
from pp_recall_detail import measure, EVENTS
from pp_recall_overlap import rows


class TestSlots(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((3, 12))
        self.x[:, 1:6] = [[1, 2, 6, 9, 10], [1, 2, 6, 9, 10], [2, 2, 4, 7, 8]]
        self.x[:, 7] = 1024
        a = np.zeros((3, 10))
        a[:, 2] = [7, 7, 5]
        a[:, 5] = [8, 8, 6]
        self.a = a
        self.c = np.array([[3, 5, 0, 256, 768, 0.75], [3, 5, 0, 0, 768, 1.0], [0] * 6])
        self.g = [
            np.array(
                [[0, 2, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0], [9, 2, 0, 0, 0, 0]], float
            )
            for _ in range(2)
        ]

    def score(self, group="all", age=20):
        it = summarize("run", self.x, self.a, self.g, self.c, age, trim=0)
        return next(
            r for r in it if r["group"] == group and r["phase"] == "decision_done"
        )

    def test_same_rank_time_is_a_union(self):
        r = self.score()
        self.assertEqual(
            (r["n"], r["total_s"], r["vacant_s"], r["latest_early_s"]), (2, 4, 2, 1)
        )
        self.assertEqual(self.score("some")["vacant_s"], 2)
        self.assertEqual(self.score("none")["vacant_s"], 2)

    def test_other_decoder_has_its_own_row(self):
        self.x[1, 0] = 1
        r = self.score()
        self.assertEqual((r["vacant_s"], r["latest_early_s"]), (4, 3))

    def test_stale_or_ready_is_not_empty(self):
        self.assertEqual(self.score(age=1)["vacant_s"], 0)
        self.g[0][1, 4] = 1
        self.assertEqual(self.score()["vacant_s"], 0)

    def test_drops_repeated_admit(self):
        r = {
            k: [(t, {"prompt": "1024"})]
            for k, t in zip(EVENTS, [2.2, 2.6, 3, 4, 5, 6, 9])
        }
        self.c[1:] = 0
        out = list(measure({"a": r}, self.x, self.a, self.c))
        self.assertEqual(out[-1]["p50"], 0.75)
        self.assertEqual(out[3]["p50"], 1.0)
        with self.assertRaises(ValueError):
            list(measure({"a": r, "b": r}, self.x, self.a, self.c))
        r["recall_eval"][0] = (2.1, {})
        with self.assertRaises(ValueError):
            list(measure({"a": r}, self.x, self.a, self.c))

    def test_comparison_keeps_before_and_after_separate(self):
        data = [
            (0, 256, 768, 0.75, 256, 768, 0, 256, 512, 256, None, True),
            (0, 0, 768, 0.9, 768, 768, 0, 768, 0, 768, None, False),
        ]
        out = {r["group"]: r for r in rows("run", data, self.x, self.a)}
        self.assertEqual(out["landed"]["overlap"], 256)
        self.assertEqual(out["landed"]["tokens"], 1536)
        self.assertEqual(out["same_host_all"]["n"], 1)
        self.assertEqual(out["none"]["overlap"], 0)


if __name__ == "__main__":
    unittest.main()
