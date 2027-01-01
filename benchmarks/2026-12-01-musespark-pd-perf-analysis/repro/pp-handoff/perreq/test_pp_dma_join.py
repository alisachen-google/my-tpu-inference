"""Regression checks for published summary arithmetic and boundary handling."""

import csv
import gzip
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

from pp_dma_join import aggregate

P = Path(__file__).parent


def records(name):
    with (P / name).open() as f:
        return list(csv.DictReader(f))


class CheckReplay(unittest.TestCase):
    def test_measured_pool_weights(self):
        rows = records("pp_dma_jan01.csv")
        self.assertEqual(len({(r["job"], r["rank"]) for r in rows}), 32)
        for r in rows:
            ratio = 7 if r["rank"] == "PP7" else 3
            for d in ("h2d", "d2h"):
                self.assertEqual(
                    int(r[d + "_bytes"]),
                    4096
                    * (int(r[d + "_tokens_kv"]) + ratio * int(r[d + "_tokens_swa"])),
                )

    def test_matched_arms(self):
        rows = records("pp_dual_jan01.csv")
        self.assertEqual(len(rows), 24)
        arms = defaultdict(set)
        for r in rows:
            self.assertEqual(int(r["declined"]), 0)
            arms[(r["cc"], r["mode"], r["requests"], r["prompt"])].add(r["pr"])
            for d in ("read", "written"):
                self.assertEqual(
                    int(r[d + "_all_MiB"]),
                    7 * int(r[d + "_pp0_MiB"]) + int(r[d + "_pp7_MiB"]),
                )
        self.assertEqual(len(arms), 8)
        self.assertTrue(all(v == {"175", "181", "182"} for v in arms.values()))

    def test_boundary_rollover(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "x.collect.txt").write_text("timed window 23:59:00 to 00:01:01 UTC")
            with gzip.open(root / "x.prefill.gz", "wt") as f:
                for at in ["00:00:00", "00:00:01", "00:01:01"]:
                    f.write(
                        f"[2027-01-01 {at} PP3 PID1] Cache DMA queued over 60s: h2d_bytes=12 h2d_ops=1\n"
                    )
            (row,) = aggregate("x", root)
            self.assertEqual(row["h2d_bytes"], 12)
            self.assertEqual(row["h2d_ops"], 1)


if __name__ == "__main__":
    unittest.main()
