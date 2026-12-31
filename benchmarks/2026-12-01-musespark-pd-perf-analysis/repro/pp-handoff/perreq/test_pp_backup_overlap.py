"""Synthetic checks for the backup and decode comparison tools."""

import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from pp_backup_index import index
from pp_backup_overlap import intervals, matched, trace
from pp_draft_span import view
from pp_first_placement import replay
from target_mix import Turn


class TestTiming(unittest.TestCase):
    def test_precise_cri_clock_and_missing_len(self):
        with TemporaryDirectory() as d:
            base = Path(d)
            folder = base / "job/logs/replica-decode-1/pod"
            folder.mkdir(parents=True)
            stamp = b"2026-12-31T02:00:21.351112123-08:00 stdout F [2026-12-31 10:00:21 TP0 PID1] [dram-offload-trace] "
            with gzip.open(folder / "sglang-server.0.1.gz", "wb") as f:
                f.write(
                    stamp + b"ev=store_push result=stored seq=1 len=8 new_pages=1\n"
                )
                f.write(stamp + b"ev=store_push result=dropped seq=2\n")
                f.write(
                    stamp.replace(b"TP0", b"TP1")
                    + b"ev=store_push result=stored seq=3 len=8\n"
                )
            index((base, base, "job", "decode-1"))
            rows = list(trace(base / "job.decode-1.backups"))
            self.assertEqual(len(rows), 2)
            self.assertAlmostEqual(rows[0][0], 36021.351112)
            self.assertEqual(rows[0][1:], ("store_push", 1, 8, 1, 1, 0))
            self.assertEqual(rows[1][5], 0)

    def test_unsorted_overlapping_intervals(self):
        t = np.arange(6)
        a, b = np.array([2, 0, 1]), np.array([5, 2, 3])
        np.testing.assert_equal(intervals(t, a, b), [1, 2, 2, 1, 1, 0])
        np.testing.assert_equal(
            intervals(t, a, b, np.array([100, 10, 1])), [10, 11, 101, 100, 100, 0]
        )

    def test_mixed_workload(self):
        z = np.zeros((9, 11))
        z[:, 1] = [10, 10, 10, 12, 10, 12, 12, 12, 80]
        z[:4, 9] = 32000
        z[4:, 9] = 64000
        z[8, 10] = 1
        z[[3, 5, 6, 7, 8], 7:9] = 1
        count, bins, base, inside, diff = matched(z, 1, 16384, 1, 60)
        self.assertEqual((count, bins), (2, 2))
        self.assertEqual((base[0], inside[0], diff[0]), (10, 12, 2))
        self.assertEqual(matched(z, 2, 16384, 1, 60), [])
        self.assertEqual(matched(z[:0], 1, 16384, 1, 60), [])

    def test_extrema_belong_to_different_ranks(self):
        tr = np.array(
            [
                [[10, 20, 100, 170, 171, 180], [12, 20, 101, 170, 171, 180]],
                [[181, 250, 266, 310, 311, 312], [205, 242, 261, 307, 311, 312]],
            ]
        )
        z = view(np.array([[101e-6, 0.165, 4, 4, 0.069, 0.045]]), tr)
        np.testing.assert_allclose(z[0, :3], [0.024, 0.008, 0.037])

    def test_sticky_placement_follows_a_changed_first_visit(self):
        def first(start, end):
            return Turn(start, end, 1024, 5, 10, 0.01, 1.0, 1)

        a = "fallback_no_affinity"
        rows = [
            (first(0, 2), "x", a, 0, 1, False),
            (first(0.3, 1), "y", a, 0, 1, False),
            (first(1.1, 2), "y", "sticky", 0, None, False),
        ]
        self.assertEqual(replay(rows, "original", 2)[:3], [2, 0, 0])
        self.assertEqual(replay(rows, "both", 2)[:3], [2, 1, 2])


if __name__ == "__main__":
    unittest.main()
