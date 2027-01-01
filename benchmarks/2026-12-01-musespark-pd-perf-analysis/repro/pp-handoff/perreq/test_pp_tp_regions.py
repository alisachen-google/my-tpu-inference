import unittest
from pp_tp_regions import split_regions


class TestRegions(unittest.TestCase):
    def test_siblings_and_gaps(self):
        result = split_regions(
            1_000_000,
            19_000_000,
            [
                (lo * 10**6, hi * 10**6, k)
                for lo, hi, k in [
                    (0, 1, "previous"),
                    (6, 10, "moe"),
                    (2, 5, "attention"),
                    (8, 9, "pair"),
                    (6, 9, "experts"),
                    (10, 13, "moe"),
                    (19, 20, "next"),
                ]
            ],
        )
        self.assertEqual(
            result["us"], dict(kernel=8, attention=3, moe=4, experts=2, pair=1)
        )
        self.assertEqual(result["inclusive"]["moe"], 7)
        self.assertEqual(result["count"]["moe"], 2)
        self.assertEqual(sum(g[-1] for g in result["gaps"]), 8)
        self.assertEqual(result["elapsed"], 18)

    def test_same_bounds_and_no_events(self):
        a = split_regions(0, 20, [(5, 14, "parent"), (5, 14, "inner")])
        self.assertEqual(a["us"]["parent"], 0)
        self.assertEqual(a["us"]["inner"], 9e-6)
        b = split_regions(0, 10**6, [])
        self.assertEqual(b["gaps"], [("start", "end", 1)])

    def test_bad_spans(self):
        for start, end, marks in [
            (1, 1, []),
            (1, 10, [(0, 5, "x")]),
            (1, 10, [(2, 11, "x")]),
            (1, 10, [(2, 6, "x"), (3, 7, "y")]),
            (1, 10, [(5, 3, "x")]),
        ]:
            with self.assertRaises(ValueError):
                split_regions(start, end, marks)


if __name__ == "__main__":
    unittest.main()
