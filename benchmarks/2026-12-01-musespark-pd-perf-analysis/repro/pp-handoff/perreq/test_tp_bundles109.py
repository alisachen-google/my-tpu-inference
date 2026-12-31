"""Regression tests for the offline schedule reader. No TPU required."""

import tempfile
import unittest
from pathlib import Path

import tp_bundles109 as p


class Reader(unittest.TestCase):
    def parse(self, lines):
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            (d / "muse_megakernel_a-final_bundles.txt").write_text("\n".join(lines))
            (d / "muse_megakernel_a-schedule-analysis_final_bundles.txt").write_text(
                "ignore"
            )
            return p.summarize(d)

    def test_loop_and_prefix(self):
        d = self.parse(
            [
                "0 LB: > { Start region 1 ;; %x = vrot.slane }",
                "0x1   : > { %a = vld [vmem:[#allocation43_spill] ss:$2 sm:$0xff] }",
                "0x2   : > { %p = sbr.rel target = $region2 }",
                "0x3 CT: > { Start region 2 ;; %b = dma.hbm_to_vmem /*size_in_granules=*/2048, }",
                "0x4   : > { %p = sbr.rel target = $region1 }",
            ]
        )
        self.assertEqual(d["full"]["stride2"], 1)
        self.assertEqual(d["full"]["vmem_spill_refs"], 1)
        (row,) = d["loops"]
        self.assertEqual(row["prefix"]["bundles"], 2)
        self.assertEqual(row["prefix"]["dma"], 0)
        self.assertEqual(row["body"]["dma_granules"], 2048)
        self.assertEqual(row["body"]["branches"], 2)

    def test_bad_pc(self):
        with self.assertRaises(ValueError):
            self.parse(["0x1   :  { }"])

    def test_missing_backedge(self):
        with self.assertRaises(ValueError):
            self.parse(["0 LB: > { Start region 1 }"])

    def test_missing_dma_size_is_unknown(self):
        row = self.parse(["0  :  { %x = dma.hbm_to_vmem }"])
        self.assertIsNone(row["full"]["dma_granules"])

    def test_nested(self):
        row = self.parse(
            [
                "0 LB: > { Start region 10 }",
                "0x1 LB: >> { Start region 20 }",
                "0x2   : >> { %a = sbr.rel target = $region20 }",
                "0x3   : > { %b = sbr.rel target = $region10 }",
            ]
        )
        self.assertEqual([x["body"]["bundles"] for x in row["loops"]], [4, 2])


if __name__ == "__main__":
    unittest.main()
