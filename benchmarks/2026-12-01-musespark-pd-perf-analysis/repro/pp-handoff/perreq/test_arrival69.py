"""Synthetic fixtures for the workload-independent check."""

import gzip
from pathlib import Path
import tempfile
import unittest
import numpy as np
from arrival_times69 import raw_holds, read_pp
from arrival_pair69 import events, match, report, block_check
from arrival_exposure69 import counted, project


class Data(unittest.TestCase):
    def test_shards(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "example-prefill-0" / "sample"
            p.mkdir(parents=True)
            path = p / "sglang-server.0.a.gz"
            header = "2026-12-30T06:00:00.003001002-08:00 stdout F [2026-12-30 14:00:00 PP0 PID80]"
            with gzip.open(path, "wt") as stream:
                print(
                    header,
                    "ev=admit room=17 sid=example prompt=130 device=2 host=1",
                    file=stream,
                )
                print(
                    header, "Prefill batch, #new-seq: 1, #new-token: 127,", file=stream
                )
                print(
                    header,
                    "PP prefill row released rid=test ok: launch->result 20.1 ms, result->release 30.2 ms, hold 50.3 ms",
                    file=stream,
                )
            rows, rel, _, batches = read_pp(Path(temp))
            self.assertEqual(rows["17"][1:], (130, 2, 1))
            self.assertAlmostEqual(rows["17"][0], 50400.003001)
            self.assertEqual(batches[0][1:], (1, 127))
            self.assertAlmostEqual(rel[b"test"][2], 50400.003001 - 0.0302)
            p2 = Path(temp) / "example-decode-0" / "sample"
            p2.mkdir(parents=True)
            dest = p2 / path.name
            line = (
                header.replace("PP0", "TP0")
                + " Raiden pipeline room 17: this decode holds 256 tokens, receives 9 pages"
            )
            with gzip.open(dest, "wt") as stream:
                print(line, file=stream)
                print(line.replace("TP0", "TP1"), file=stream)
            self.assertEqual(raw_holds(Path(temp), 0), {"17": (50400, 256, 9)})
            with gzip.open(dest, "at") as stream:
                print(line, file=stream)
            with self.assertRaises(ValueError):
                raw_holds(Path(temp), 0)


def setup():
    # Every measured cycle is 10 ms. No other client boundary falls inside.
    cycles = np.array(
        [[0, 5 + i * 0.01, 4, 400000, 10, 8, 1, 1, 4, 8] for i in range(2000)], float
    )
    rows = np.array(
        [
            [1, 13, 14, 0, 10, 260000, 257000, 0, 3000, 0, 1016, 0, 301, 300],
            [5, 22, 23, 0, 20, 260000, 257000, 0, 3000, 257792, 9, 0, 301, 300],
        ],
        float,
    )
    releases = np.array([[10.005], [20.005]])
    return rows, cycles, releases


class Study(unittest.TestCase):
    def test_strict(self):
        r, c, z = setup()
        found = events(r, c, z)
        self.assertEqual(found.shape, (2, 19))
        self.assertEqual(report(found)["matched"], [0.0] * 4)
        self.assertEqual(len(events(r, c, z, opposite=True)), 0)
        self.assertEqual(len(events(r, c, z + 0.023)), 0)
        self.assertEqual(len(events(r, np.delete(c, 500, axis=0), z)), 1)
        c[500, 2] = 3
        self.assertEqual(len(events(r, c, z)), 1)
        c[500, 2] = 4
        r[0, 1] = 10.1
        self.assertEqual(len(events(r, c, z)), 1)

    def test_matching(self):
        a = events(*setup())
        b = np.vstack([a, a[0]])
        self.assertEqual(len(match(b)), 1)
        a[0, 10] += 2
        self.assertEqual(block_check([a], reps=12)["mean"][0], 2.0)
        for col, value in [(0, 800), (1, 1), (3, 5), (4, 800000), (6, 7900)]:
            x = a.copy()
            x[0, col] = value
            self.assertEqual(len(match(x)), 0)

    def test_overlaps(self):
        v = counted(np.array([0, 1, 2, 3]), np.array([1, 2]), -1, 1)
        np.testing.assert_array_equal(v, [1, 2, 1, 0])

    def test_projection(self):
        r, c, z = setup()
        x = project(r, c, z, [300.0, 300.0, 350.0])
        self.assertEqual(x["unassigned"], 1)
        self.assertEqual(x["p90"]["0"], x["p90"]["1"])
        incoming = r[0].copy()
        r[0, 1:3] = 9, 10
        r[0, 4] = 7
        r[0, 10] = 9
        r[1, 1:3] = 9, 10
        r[1, 4] = 8
        incoming[13] = 0
        r = np.vstack([r, incoming])
        x = project(r, c, z, [300.0, 300.0, 350.0])
        self.assertEqual(x["affected"], 50)
        self.assertEqual(x["removed_us"], 49000)
        self.assertGreater(x["p90"]["1"], x["p90"]["0.25"])
        with self.assertRaises(ValueError):
            project(r, c, z, [300.0])


if __name__ == "__main__":
    unittest.main()
