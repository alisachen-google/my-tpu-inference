"""Synthetic joins, page attribution, and a check on the local P90 sensitivity."""

import unittest

from test_arrival69 import setup

from link98 import align, report


def records():
    rows, cycles, releases = setup()
    # Reverse the client order to require key-based alignment.
    group = (
        [],
        [
            (r[0] * 1e6, r[1] * 1e6, r[2] * 1e6, r[5], r[12], r[10], [])
            for r in rows[::-1]
        ],
    )
    groups = [group, ([], [])]
    costs = {("16", 0): dict(pages=[9, 1016]), ("64", 0): dict(pages=[10, 16])}
    return rows, cycles, releases, [300.0, 300.0, 350.0], groups, costs


class TestLink(unittest.TestCase):
    def test_join_and_pages(self):
        (result,) = report(*records())
        self.assertEqual((result["fewer"], result["more"]), (1, 1))
        self.assertEqual(result["saved"], 999)
        self.assertEqual(result["hot_saved"], 1000)
        self.assertEqual(result["clean_removals"], 1)
        self.assertEqual(result["clean_additions"], 0)

    def test_wrong_baseline_not_timed(self):
        data = records()
        data[-1]["16", 0]["pages"] = [9, 1000]
        (result,) = report(*data)
        self.assertEqual(result["clean_removals"], 0)
        self.assertEqual(result["affected"], 0)
        self.assertEqual(result["p90"]["0"], result["p90"]["1"])

    def test_ambiguous_or_unrelated(self):
        for col in [1, 2, 3, 5, 10, 12]:
            rows, *_, groups, _ = records()
            rows[0, col] += 1
            with self.assertRaises(AssertionError):
                align(rows, groups)
        rows, *_, groups, _ = records()
        groups[0][1].append(groups[0][1][0])
        with self.assertRaises(AssertionError):
            align(rows, groups)

    def test_row_not_in_trace_does_not_change_rate(self):
        data = records()
        data[-2][0][1].append([0, 0, 0, 400, 23, 2, []])
        (result,) = report(*data)
        self.assertEqual(result["dropped"], 1)
        self.assertEqual(result["p90"]["0"], 300.0)


if __name__ == "__main__":
    unittest.main()
