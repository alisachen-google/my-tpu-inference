"""Validate the limits and history model on small anonymous sessions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from origin95 import Row, aggregate, eligible
from walk_summary95 import read


def item(index, p, extra=3, h=0, *, dest="a", session="test", span=1):
    return Row(index, index + span, dest, session, p, extra, h, h)


class CheckModel(unittest.TestCase):
    def test_last_uncommitted(self):
        prev = item(0, 7, 1)
        cur = item(1, 14, h=8)
        self.assertEqual(eligible(prev, cur, 4, 3)["observed_span"], 0)
        self.assertEqual(eligible(prev, cur, 4, 3, 0)["observed_span"], 1)

    def test_cap_and_partial_prompt_page(self):
        v = eligible(item(0, 7, 10), item(1, 15, h=8), 4, 3)
        self.assertEqual(v["previous_generated"], 9)
        self.assertEqual(v["page_eligible"], 9)
        self.assertEqual(v["window_eligible"], 5)
        self.assertEqual(v["observed_span"], 1)
        self.assertEqual(v["potential_pages"], 2)
        self.assertEqual(v["covered_pages"], 1)

    def test_other_branch(self):
        v = eligible(item(0, 4, 5), item(1, 20, h=16), 4, 3)
        self.assertEqual(v["observed_span"], 4)
        self.assertEqual(v["covered_pages"], 1)

    def test_reuse_candidates(self):
        second = item(1, 20, h=16)
        first = item(0, 12, 5)
        stats, rows = aggregate([second, first], 4, 3)
        self.assertEqual(stats["same"]["n"], 1)
        self.assertEqual(rows, [[20, 3, 16, [8, 12]], [12, 5, 0, []]])

    def test_route_unseen_and_move(self):
        items = [
            item(0, 12),
            item(1, 20, h=16, dest="b"),
            item(2, 28, dest=""),
            item(3, 36, h=32, dest="b"),
        ]
        stats, rows = aggregate(items, 4, 3)
        self.assertEqual(stats["switch"]["n"], 1)
        self.assertEqual(stats["unknown"]["n"], 2)
        self.assertEqual([x[3] for x in rows], [[], [], []])

    def test_zero_resets_past_and_overlap_resets(self):
        items = [item(0, 12), item(1, 20), item(2, 28, h=24, span=3), item(3, 36, h=32)]
        stats, rows = aggregate(items, 4, 3)
        self.assertEqual(stats["same_miss"]["n"], 1)
        self.assertEqual(stats["unknown"]["n"], 2)
        self.assertEqual(rows[2][3], [16, 20])
        self.assertEqual(rows[3][3], [])

    def test_valid_and_bad_measurements(self):
        t = dict(i=0, h=256, p=2303, depth=1, cuts=0, o=1, ms=[[1.0, 1.0]] * 4)
        with TemporaryDirectory() as d:
            path = Path(d) / "rows"
            path.write_text(json.dumps(t))
            raw, info = read(path, 1)
            self.assertEqual(raw.shape, (1, 4, 2))
            self.assertEqual(int(info[0][-1]), 1)
            with self.assertRaises(AssertionError):
                read(path, 2)
            path.write_text(json.dumps(dict(t, depth=0)))
            with self.assertRaises(AssertionError):
                read(path, 1)


if __name__ == "__main__":
    unittest.main()
