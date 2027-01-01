"""Checks for stage and device timing with short, competing requests."""

import tempfile
from pathlib import Path
import unittest
import numpy as np

from pp7_device_rows import rows
from pp7_draft_tail import measure
from pp_result_wait import exposure


class TestTurn(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.steps = np.zeros((2, 18))
        self.steps[:, 17] = 100.0
        self.g = np.array(
            [
                [10.0, 1.0, 0.0, 1.0, 0.0, 0.0],
                [10.4, 1.0, 0.0, 1.0, 0.0, 0.0],
                [10.8, 2.0, 0.0, 1.0, 0.0, 0.0],
            ]
        )
        self.z = dict(
            q0=self.g,
            q1=self.g.copy(),
            x=np.array(
                [
                    [
                        0,
                        10.0,
                        10.0,
                        10.01,
                        10.7,
                        10.8,
                        10.02,
                        5000.0,
                        200.0,
                        4096.0,
                        0.0,
                        1024.0,
                    ]
                ]
            ),
            ages=np.array([[0, 0, 10.05, 10.05, 10.2, 10.2, 0, 0, 0, 0]]),
        )
        (self.path / "t.module").write_text(
            "10.08 10.10 10.20 muse_spark_split1024_fwd\n"
            "10.09 10.20 10.21 dflash_split1032_fwd\n"
            "10.30 10.31 10.41 muse_spark_split2048_fwd\n"
            "10.33 10.41 10.42 dflash_split2056_fwd\n"
        )
        t = np.arange(990, 1090)
        rr = np.where((t >= 1060) & (t < 1065), 2.0, 1.0)
        self.cycles = np.column_stack(
            (t / 100.0, np.full(len(t), 10.0), rr, np.roll(rr, -1))
        )

    def device(self):
        np.savez(self.path / "t.ext.npz", **self.z)
        np.savez(self.path / "t.rows.npz", x=self.steps)
        for name in ("decode", "decode2"):
            np.save(self.path / ("t." + name + ".cycle86.npy"), self.cycles)
        return [
            r
            for r in rows("t", self.path, self.path, self.path, self.path, trim=0)
            if r["mode"] == "carry" and r["ms"] == 50
        ]

    def test_split(self):
        first = next(measure("t", self.path, self.z, self.steps, 0.5, 0))
        self.assertEqual(first["draft_max"], 0.01)
        self.assertEqual(first["until_next_min"], 0.09)
        self.assertEqual(first["tail_min"], 0.4)
        self.assertEqual(first["after_check_max"], 0.1)
        self.assertEqual(
            first["post_forward"], next(exposure("t", self.z, 0.5, 0))["post_forward"]
        )

    def test_both_edges_and_first_rise(self):
        a, b = self.device()
        self.assertEqual(a["post_forward"], 0.54)
        self.assertEqual(a["next_all_max"], 0.39)
        self.assertEqual(a["next_last_max"], 0.29)
        self.assertEqual(b["post_forward"], 0)

    def test_do_not_duplicate_one_spare_row(self):
        for key in ("x", "ages"):
            self.z[key] = np.repeat(self.z[key], 2, axis=0)
        self.z["x"][1, 4] = 10.4
        first = next(measure("t", self.path, self.z, self.steps, 0.5, 0))
        self.assertEqual(first["tail_min"], 0.1)
        self.assertEqual(first["tail_max"], 0.4)
        self.assertEqual(first["post_forward"], 0.6)
        self.assertEqual(self.device()[0]["post_forward"], 0.54)

    def test_early_check_and_no_future_handoff(self):
        self.z["x"][0, 4] = 10.08
        first = next(measure("t", self.path, self.z, self.steps, 0.5, 0))
        self.assertEqual(first["after_check_min"], 0.6)
        self.assertEqual(self.device()[0]["tail_max"], 0)
        self.z["x"][0, 4] = 10.7
        self.z["ages"][0, [1, 5]] = 1, 10.41
        first = next(measure("t", self.path, self.z, self.steps, 0.5, 0))
        self.assertEqual(first["until_next_min"], 0.28)
        self.assertEqual(first["tail_max"], 0)

    def test_mismatched_draft_and_width(self):
        self.cycles[12, 2] = 2
        with self.assertRaises(AssertionError):
            self.device()
        f = self.path / "t.module"
        f.write_text(f.read_text().replace("split1032", "split2056"))
        with self.assertRaises(AssertionError):
            next(measure("t", self.path, self.z, self.steps, 0.5, 0))


if __name__ == "__main__":
    unittest.main()
