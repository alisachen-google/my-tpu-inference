"""Fast structural checks for the anonymous turnover analyses."""

import gzip
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cycle_service86 import account, mappings, result
from queue_snapshots87 import extract
from turnover87 import around, counts, summary, turns
from turnover_tail87 import apply, gaps, projected


def example():
    return np.array(
        [
            [1.0, 10, 4, 4, 7, 1],
            [1.01, 15, 4, 3, 7, 1],
            [1.025, 15, 3, 4, 7, 1],
            [1.04, 10, 4, 4, 7, 1],
        ]
    )


def snapshots():
    return np.array(
        [[0.94, 4, 1, 2], [1.01, 4, 2, 0], [1.04, 4, 1, 0], [1.06, 4, 1, 5]]
    )


class TestTurnover(unittest.TestCase):
    def test_votes(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "votes"
            p.write_text(
                "program observations by rows {12:{4:5},13:{3:4},14:{3:11,4:15}}"
            )
            self.assertEqual(mappings(p), [{12: 4}])

    def test_account(self):
        a = account(example(), 4)
        self.assertEqual(
            (a["rows"], a["ms"], a["full_n"], a["switch_n"]), (15, 50, 2, 2)
        )
        self.assertEqual(a["switch_extra"], 5)
        b = result([example()], 4, 0.05, 60, 300, 3000, 4000)
        self.assertEqual(
            (b["coverage"], b["implied_al"], b["all_full_tpc"]), (1, 4, 4000)
        )

    def test_short_pair(self):
        c = summary(counts(example(), snapshots(), 4, {}))
        self.assertEqual(
            (
                c["falls"],
                c["one"],
                c["adj"],
                c["brief"],
                c["known"],
                c["two"],
                c["deep"],
            ),
            (1, 1, 1, 1, 1, 1, 0),
        )
        self.assertEqual((c["adj_ms"], c["ref_ms"]), (30, 20))
        self.assertAlmostEqual(c["ideal_pct"], 100 * 5 / 15, 4)

    def test_no_credit_for_larger_drop_or_pause(self):
        x = example()
        x[1, 3] = x[2, 2] = 2
        self.assertEqual(len(turns(x, 4, 100)[2]), 0)
        self.assertEqual(len(turns(example(), 4, 15)[2]), 0)

    def test_gapped_or_disagreeing_cycles(self):
        x = example()
        x[2:, 0] += 0.1
        self.assertFalse(turns(x, 4, 100)[1].any())
        x = example()
        x[2, 2] = 2
        self.assertFalse(turns(x, 4, 100)[1].any())

    def test_invalid_shape(self):
        with self.assertRaises(ValueError):
            turns(example(), 3, 100)
        with self.assertRaises(ValueError):
            account(example(), 3)

    def test_snapshots_are_strictly_outside(self):
        okay, q = around(snapshots(), np.array([1.01]), np.array([1.04]), 0.1)
        self.assertTrue(okay[0])
        self.assertEqual(q[0], 2)
        ok, _ = around(snapshots(), np.array([1.01]), np.array([1.04]), 0.04)
        self.assertFalse(ok[0])
        ok, _ = around(snapshots()[1:], np.array([1.01]), np.array([1.04]), 0.1)
        self.assertFalse(ok[0])

    def test_retain_reference_gap(self):
        tr = np.zeros((5, 8, 4))
        for i, launch in enumerate([1000000, 1010000, 1025000, 1040000, 1050000]):
            tr[i, :, :] = [launch - 2000, launch - 1000, launch, launch + 7000]
        left, right, n = gaps(example(), snapshots(), tr, 4)
        self.assertEqual(n, 1)
        self.assertAlmostEqual((right - left).sum(), 10000)
        shares = apply(
            (left, right), np.array([[1000000, 1050000, 200], [1050000, 1100000, 250]])
        )
        np.testing.assert_allclose(shares, [0.2, 0])
        self.assertEqual(projected(np.array([200, 250]), shares)[-1], 250)

    def test_utc_and_replica(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "task-decode-0" / "attempt-a"
            p.mkdir(parents=True)
            f = p / "sglang-server.0.001.gz"
            line = b"2026-12-30T07:30:01.125-08:00 stdout F [time TP0 PID0] Decode batch, #running-req: 4, #transfer-req: 2, #queue-req: 6\n"
            with gzip.open(f, "wb") as out:
                out.write(line * 100 + line.replace(b"TP0", b"TP1"))
            x = extract(Path(d), 0)
            self.assertEqual(len(x), 100)
            np.testing.assert_allclose(x[0], [55801.125, 4, 2, 6])
            p = p.parent / "attempt-b"
            p.mkdir()
            (p / f.name).write_bytes(f.read_bytes())
            with self.assertRaises(ValueError):
                extract(Path(d), 0)


if __name__ == "__main__":
    unittest.main()
