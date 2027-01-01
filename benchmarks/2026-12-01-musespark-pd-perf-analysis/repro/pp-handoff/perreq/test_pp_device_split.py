"""Check the Jan 1 replay matrix without access to private traces or devices."""

import csv
import itertools
import unittest
from pathlib import Path

from pp_device_split import PAGE, pools

CC = (62, 70, 76, 84)
MODES = ("native", "latenative")
COMMON = (16, 32, 48, 64)


def rows(name):
    with Path(__file__).with_name(name).open() as f:
        return [
            {k: int(v) if v.isdecimal() else v for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


class TestJan01(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.split = rows("pp_split_jan01.csv")
        cls.policy = rows("pp_policy_jan01.csv")
        cls.pressure = rows("pp_split_pressure_jan01.csv")

    def test_coverage(self):
        ratios = {
            (r["cc"], r["pr"], r["group"], r["denom"], r["mode"]) for r in self.split
        }
        expect = set(itertools.product(CC, (175, 182), ("ratio",), COMMON, MODES))
        expect.update(
            itertools.product(CC, (175,), ("ratio",), (24, 96, 128), ("native",))
        )
        expect.update(
            itertools.product(CC, (175, 182), ("cy", "my"), (16,), ("native",))
        )
        self.assertEqual(ratios, expect)
        self.assertEqual(len(self.split), len(expect))
        keys = {
            (r["cc"], r["source"], r["denom"], r["mode"], r["policy"])
            for r in self.policy
        }
        expect = set(itertools.product(CC, ("stock",), COMMON, MODES, ("lru",)))
        expect.update(itertools.product(CC, ("fifo",), COMMON[1:], MODES, ("fifo",)))
        for src, types in (
            (
                "ord",
                ["lru", "slru", "slru:4", "lfu", "tlru:8192", "tlru:32768", "fifo"],
            ),
            (
                "tier",
                [
                    f"{p}@{t}"
                    for p in ("lfu", "slru", "fifo")
                    for t in ("device", "host")
                ],
            ),
        ):
            expect.update(itertools.product(CC, (src,), (16, 48), ("native",), types))
        self.assertEqual(keys, expect)
        self.assertEqual(len(self.policy), len(expect))

    def test_pool_estimates(self):
        for row in self.split + self.policy:
            group = row.get("group", "ratio")
            b = 5032960 if row["cc"] == 76 else 5029888
            f, s = row["full_capacity"], row["swa_capacity"]
            self.assertEqual((f % PAGE, s % (8 * PAGE)), (0, 0))
            if group != "ratio":
                self.assertEqual(
                    (f, s), {"cy": (5192448, 430080), "my": (5360896, 440320)}[group]
                )
                continue
            self.assertEqual((f, s), pools(b, 419840, row["denom"]))
            for weight in (3, 7):
                self.assertLessEqual(f + weight * s, b + weight * (b // 16 + 13 * 8192))
        # Capacity accounting alone cannot decide the 1/128 case.
        self.assertEqual(pools(5032960, 419840, 48), (5624832, 223232))
        self.assertEqual(len(self.pressure), 14)
        windows = [r for r in self.pressure if r["pool"] == "swa"]
        self.assertEqual(len(windows), 7)
        peak = max(windows, key=lambda r: r["peak_high"])
        self.assertEqual((peak["peak_low"], peak["peak_high"]), (153241, 157440))
        self.assertLess(pools(5029888, 419840, 128)[1], peak["peak_low"])
        self.assertEqual(pools(5029888, 419840, 96)[1] - peak["peak_high"], 8448)
        for r in self.pressure:
            self.assertTrue(0 <= r["peak_low"] <= r["peak_high"] <= r["cap"])
            self.assertEqual(r["peak_free_low"] + r["peak_high"], r["cap"])
            self.assertEqual(r["peak_free_high"] + r["peak_low"], r["cap"])

    def test_counts(self):
        inputs = {}
        for r in self.split + self.policy:
            desc = (r["requests"], r["prompt"], r["server_hit"])
            self.assertEqual(inputs.setdefault(r["cc"], desc), desc)
            self.assertTrue(0 <= r["device"] <= r["hit"] <= r["prompt"])
            self.assertEqual(r["miss"], r["prompt"] - r["hit"])
            self.assertEqual(r["full_written"], r["ahead"] + r["sync"])
            for op in ("read", "written"):
                self.assertEqual(
                    r[op + "_all_MiB"], 8 * r["full_" + op] + 28 * r["window_" + op]
                )

    def test_unchanged_arms(self):
        def key(r):
            return r["cc"], r["denom"], r["mode"]

        def counts(r):
            return {
                k: v
                for k, v in r.items()
                if k not in ("pr", "source", "policy", "group", "head")
            }

        stock = {key(r): counts(r) for r in self.policy if r["source"] == "stock"}
        fifo = {key(r): counts(r) for r in self.policy if r["source"] == "fifo"}
        ref = {
            key(r): counts(r)
            for r in self.split
            if r["group"] == "ratio" and r["pr"] == 175
        }
        for k, row in stock.items():
            self.assertEqual(ref[k], row)
        for r in self.policy:
            if r["source"] == "ord" and r["policy"] == "lru":
                self.assertEqual(stock[key(r)], counts(r))
            if r["source"] == "ord" and r["policy"] == "fifo" and r["denom"] == 48:
                self.assertEqual(fifo[key(r)], counts(r))


if __name__ == "__main__":
    unittest.main()
