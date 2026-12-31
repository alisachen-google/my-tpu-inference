"""Boundary checks for fixed-offer and measured stage cache summaries."""

import unittest
from types import SimpleNamespace

from stage_budget85 import benefit, layout, new_tokens
from stage_pressure85 import combine


class Geometry:
    @staticmethod
    def size_store(
        *,
        budget_bytes,
        page_bytes,
        window_page_bytes,
        window_pages,
        pages_per_window_page,
    ):
        per = window_pages * pages_per_window_page
        count = budget_bytes // (page_bytes * per + window_page_bytes * window_pages)
        return per * count, count


class Stage(unittest.TestCase):
    def test_known(self):
        c = layout(Geometry, 60, 6, 12)
        self.assertEqual(
            [c[k] for k in ("local_slots", "pages", "windows")], [1465088, 47520, 495]
        )
        p = layout(Geometry, 64, 1, 12)
        self.assertEqual(
            [p[k] for k in ("local_slots", "pages", "windows")], [244224, 50688, 528]
        )
        self.assertLess(p["total_mib"], c["total_mib"])

    def test_bad_size(self):
        for row in [(60, 0, 12), (60, 1, 0), (0, 1, 12), (-1, 6, 2)]:
            with self.assertRaises(ValueError):
                layout(Geometry, *row)

    def test_rounding(self):
        self.assertEqual(new_tokens(2501, 256, 9), 197)
        self.assertEqual(new_tokens(2501, 257, 9), 2244)
        self.assertEqual(new_tokens(2501, 0, 10), 197)
        self.assertEqual(new_tokens(2501, 256, 0), 2245)
        for args in [(100, 101, 0), (100, 1, -1)]:
            with self.assertRaises(ValueError):
                new_tokens(*args)

    def test_overlap(self):
        a = {"a": (0, 4096, 0), "b": (1, 4096, 2048), "c": (2, 4096, 1024)}
        z = {"a": (16, 12, 0), "b": (16, 4, 1)}
        result = combine(a, z, 0, 2)
        self.assertEqual(result["req"], 2)
        self.assertEqual(result["window_bound"], 3072)
        self.assertEqual(result["pending"], 1)
        self.assertEqual(result["substantial"], 1)

    def test_delta(self):
        run = SimpleNamespace(
            rooms={
                "a": dict(admit=(1, 2048), p=8192, recalled=1),
                "b": dict(admit=(4, 0), p=4096, recalled=0),
                "c": dict(admit=(5, 0), p=4096, recalled=0),
                "d": dict(p=10, recalled=0),
            },
            own={"a": 0},
        )
        ref, base = benefit(run, {"a": (16, 8, 16, 8), "b": (16, 16, 16, 0)}, 1, 5)
        _, exp = benefit(run, {"a": (24, 24, 16, 8), "b": (16, 8, 16, 0)}, 1, 5, ref)
        self.assertEqual(base["computed"], 6144)
        self.assertEqual(base["live"], 10240)
        self.assertEqual(exp["computed"], 4096)
        self.assertEqual(exp["saved"], 4096)
        self.assertEqual(exp["spent"], 2048)
        self.assertEqual(exp["matched_net"], 4096)
        self.assertEqual(exp["better"], 1)
        self.assertEqual(exp["worse"], 1)
