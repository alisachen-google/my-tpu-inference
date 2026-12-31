"""Checks for matched local differences and host call boundaries."""

import gzip
import tempfile
import unittest
from pathlib import Path
import numpy as np

from extra_programs90 import parse
from host_turnover90 import SUB, get, locate, partition
from near_clients90 import near
from paired_turnover89 import KEYS, capacity, compare, events, service


def fixture():
    x = np.array(
        [
            [1, 10, 4, 4, 7, 1],
            [1.01, 15, 4, 3, 7, 1],
            [1.025, 16, 3, 4, 7, 1],
            [1.041, 11, 4, 4, 7, 1],
        ]
    )
    q = np.array([[1.0, 4, 1, 8], [1.01, 4, 1, 0], [1.041, 4, 1, 0], [1.05, 4, 1, 5]])
    cuts = np.zeros((4, 8))
    cuts[:, 0] = 7
    cuts[:, 4] = 1
    cuts[:, 1] = x[:, 1] - 8
    return x, q, cuts


class Comparison(unittest.TestCase):
    def test_paired_turn(self):
        x, q, cuts = fixture()
        t, d, row = events(x, q, cuts, 4, 1.0, 1.1)
        self.assertEqual(t.tolist(), [1.01])
        self.assertEqual(d.tolist(), [5])
        result = dict(zip(KEYS, row[0], strict=True))
        self.assertEqual(
            (result["fall"], result["rise"], result["wall"], result["before_d"]),
            (5, 5, 10, 10),
        )

    def test_guard_neighbors(self):
        x, q, cuts = fixture()
        self.assertFalse(len(events(x, q, cuts, 4, 1.001, 1.1)[0]))
        self.assertFalse(len(events(x, q, cuts, 4, 1.0, 1.05)[0]))
        x[0, 0] -= 0.001
        self.assertFalse(len(events(x, q, cuts, 4, 0.5, 1.1)[0]))

    def test_all_phases_add(self):
        x, q, cuts = fixture()
        cuts[0, 0] += 1
        with self.assertRaises(ValueError):
            events(x, q, cuts, 4, 1.0, 1.1)

    def test_capacity(self):
        x, q, _ = fixture()
        c = capacity(x, q, 4, 1.0, 1.1)
        self.assertEqual(c["rows"], 15)
        self.assertEqual(c["full_n"], 2)
        self.assertEqual(c["change_n"], 2)
        client = np.array([1, 5, 4, 200, 90, 3, 220, 215, 3])
        row = service([c, c], client, 1.0, 1.1, 16)
        self.assertAlmostEqual(row["rows_s"], 300)
        self.assertAlmostEqual(row["rows"], 3.75)
        self.assertAlmostEqual(row["out_per_row"], 4.8)

    def test_shared_time_weights(self):
        t = np.arange(10) + 0.1
        d = np.ones(10)
        x = t[:, None]
        # Extra samples in a single arm should not upweight that block.
        pp = (np.r_[t, t[:3]], np.r_[d, d[:3]], np.vstack([x, x[:3]]) + 2)
        sp = (t, d, x)
        stats = compare([pp, sp], 0, 10, 1, 1, keys=["one"])
        self.assertEqual(stats["paired_weight"], 10)
        self.assertEqual(stats["pp_n"], 13)
        self.assertEqual(stats["low"]["one"], 2)
        self.assertEqual(stats["high"]["one"], 2)
        with self.assertRaises(ValueError):
            compare([pp, sp], 0, 10, 2, 1, keys=["one"])

    def test_mutual_unique(self):
        # One event with two clients and one client near two events must both fail.
        i, j = near(
            np.array([0.0, 3.0, 5.0, 6.0]), np.array([0.0, 2.75, 3.25, 5.5]), 0.625
        )
        self.assertEqual(i.tolist(), [0])
        self.assertEqual(j.tolist(), [0])
        with self.assertRaises(ValueError):
            near(np.array([0.0, 2.0, 1.0]), np.array([0.0]), 1.0)


def programs(n=2):
    copies = np.array(
        [[[[120 + i * 10, 124 + i * 10, 180 + i * 10] for i in range(n)]]] * 2
    ).transpose(1, 0, 2, 3)
    copies[:, 1, :, :] += 3
    d = np.array([[220, 225]])
    g = np.array([[[183, 188, 215], [187, 195, 222]]])
    return np.array([100]), d, np.array([[85, 105]]), copies, g, np.array([221])


class HostCall(unittest.TestCase):
    def test_clipped_accounting(self):
        row = partition(*programs())[0]
        result = dict(zip(SUB, row, strict=True))
        self.assertAlmostEqual(row[:9].sum(), 0.121)
        self.assertEqual(result["first"], 0.015)
        self.assertEqual(result["spread"], 0.003)
        self.assertEqual(result["middle"], 0.0)
        self.assertEqual(result["new"], 0.0)
        self.assertEqual(result["before_d"], 0.121)

    def test_refill_pair(self):
        row = partition(*programs(4))[0]
        self.assertAlmostEqual(row[:9].sum(), 0.121)
        self.assertAlmostEqual(row[4], 0.006)
        self.assertAlmostEqual(row[5], 0.014)
        self.assertAlmostEqual(row[9], 0.121)

    def test_bad_order(self):
        a = programs(4)
        a[3][0, 1, 3, 0] = 109
        with self.assertRaises(ValueError):
            partition(*a)

    def test_window_and_counts(self):
        data = np.array([[1, 2, 4], [2, 3, 5], [4, 5, 6], [8, 9, 10]])
        ix, valid = locate(data, np.array([[1, 4]]), np.array([[4, 8]]), [2, 1])
        self.assertTrue(valid.all())
        self.assertEqual(ix.tolist(), [[0, 2]])
        _, valid = locate(data, np.array([[1, 4]]), np.array([[4, 8]]), [2, 2])
        self.assertFalse(valid.any())

    def test_extraction(self):
        core = "0x0x0_TC0"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "sample-decode-1" / "pod"
            p.mkdir(parents=True)
            with gzip.open(p / "sglang-server.0.001.gz", "wb") as f:
                for t, s in enumerate(
                    [
                        f"Start scheduling program tt_jit_index_copy on device {core}",
                        f"Finish scheduling program tt_jit_index_copy on device {core}",
                        f"({core})ExecutablesComplete(tt_jit_index_copy)",
                    ],
                    1,
                ):
                    f.write(
                        f"I1230 00:00:11.00000{t} 124 tpu_pjrt_client.cc:77] {s}\n".encode()
                    )
            path = root / "anon.npz"
            parse(root, 1, path)
            with np.load(path) as data:
                self.assertEqual(
                    get(data, core, "copy").tolist(), [[11000001, 11000002, 11000003]]
                )
            with self.assertRaises(ValueError):
                parse(root, 0, path)


if __name__ == "__main__":
    unittest.main()
