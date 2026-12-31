"""Validate the paired FULL eviction replay on either side of the count fix."""

import unittest

from pp_full_order import compare, setting
from test_dual98 import REAL, fixture, item


class TestFullOrder(unittest.TestCase):
    def setUp(self):
        fixture.set_global_server_args_for_scheduler(
            fixture.ServerArgs(model_path="dummy", page_size=4)
        )

    def test_scales_tokens(self):
        self.assertEqual(
            setting("tlru32", 4),
            ("tlru", {"threshold": 128, "next_prompt_estimate": 0}),
        )
        self.assertEqual(setting("tlru32", 256)[1]["threshold"], 8192)
        self.assertEqual(setting("slru3", 4), ("slru", {"protected_threshold": 3}))
        for bad in ("slru0", "tlru-1", "tlru", "lfu17", ""):
            with self.assertRaises(ValueError):
                setting(bad, 4)

    def test_unpaired(self):
        g = ([1] * 10, [item(0, list(range(10)))])
        for modes in ((), ("lfu",), ("lru", "lru")):
            with self.assertRaises(ValueError):
                compare(g, 512 * REAL, 32 * REAL, 4, modes)
        with self.assertRaises(ValueError):
            compare(([], []), 512 * REAL, 32 * REAL, 4, ["lru"])

    def test_fixed_arrivals(self):
        original = fixture.CacheInitParams
        ids = [0, 0, 32, 64, 0, 96, 32, 0]
        g = (
            [1] * 128,
            [item(3 * i, list(range(x, x + 32))) for i, x in enumerate(ids)],
        )
        res = compare(
            g, 80 * REAL, 64 * REAL, 4, ["lru", "slru", "lfu", "tlru8", "fifo"]
        )
        self.assertEqual(res["lru"]["higher"], 0)
        self.assertEqual(res["lru"]["lower"], 0)
        for m, c in res.items():
            with self.subTest(policy=m):
                self.assertEqual(c["requests"], len(ids))
                self.assertGreater(c["scores"], 0)
                self.assertGreater(c["incoming"], 0)
                self.assertLessEqual(c["higher"] + c["lower"], len(ids))
                if m in ("lfu", "slru") and not c["nonzero"]:
                    self.assertEqual(c, res["lru"])
        self.assertIs(fixture.CacheInitParams, original)

    def test_repeatable(self):
        g = ([1] * 48, [item(0, list(range(48))), item(4, list(range(48)))])
        cfg = (g, 128 * REAL, 32 * REAL, 4, ["lru", "lfu", "slru"])
        first = compare(*cfg)
        self.assertEqual(first, compare(*cfg))
        self.assertEqual(first["lru"]["incoming"], 56)
