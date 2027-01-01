"""Exercise the stage matcher as a CLI without access to production logs."""

from contextlib import redirect_stdout
import gzip
from io import StringIO
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch


class StagesAcrossUtcBoundary(unittest.TestCase):
    def run_case(self, clocks, start, stop):
        stages = "0x0 0x1 1x1 1x0".split()
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "prefill.gz"
            with gzip.open(output, "wt") as f:
                for date, time in clocks:
                    short = date[-5:].replace("-", "")
                    print(
                        f"[{date} {time} PP0 ] Prefill batch #new-token: 64, #queue-req: 1",
                        file=f,
                    )
                    for i in range(8):
                        tag = f"({stages[i // 2]}x0_TC{i % 2})Executables"
                        for step, verb in ((0, "Start"), (9, "Complete(fwd_split1)")):
                            print(
                                f"I{short} {time}.{10 * i + step:03d}  7 tpu_pjrt_client.cc:1] {tag}{verb}",
                                file=f,
                            )
            script = Path(__file__).with_name("stagewait.py")
            args = [str(script), str(output), start, stop]
            with patch.object(sys, "argv", args), redirect_stdout(StringIO()):
                return runpy.run_path(str(script))

    def test_year_boundary_before_measurement(self):
        result = self.run_case(
            [
                ("2026-12-31", "23:59:59"),
                ("2027-01-01", "00:00:02"),
                ("2027-01-01", "00:00:03"),
            ],
            "00:00:02",
            "00:00:04",
        )
        self.assertEqual(result["R"], [1, 2])
        self.assertEqual([v[0] for v in result["BL"]], [-1, 2, 3])
        self.assertAlmostEqual(result["prev"][result["ORDER"][-1]][1], -0.921)
        self.assertEqual(result["sec"]("00:00:03.001"), 3.001)

    def test_after_measurement_and_noon(self):
        result = self.run_case(
            [
                ("2026-12-31", "23:59:56"),
                ("2026-12-31", "23:59:57"),
                ("2027-01-01", "00:00:01"),
            ],
            "23:59:57",
            "23:59:59",
        )
        self.assertEqual(result["R"], [1])
        self.assertEqual([v[0] for v in result["BL"]], [86396, 86397, 86401])
        self.assertEqual(result["sec"]("12:00:00"), 43200)

    def test_reject_crossing_window(self):
        with self.assertRaisesRegex(ValueError, "same-day"):
            self.run_case([], "23:59:59", "00:00:30")


if __name__ == "__main__":
    unittest.main()
