"""Receiver audit tests, only synthetic count and timing inputs."""

import gzip
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from static_visibility68 import check_width, assign_holds, paired, visible, hold_records
from stream_visibility68 import audit, p90, read


class Static(unittest.TestCase):
    def test_check_width(self):
        # 25 outputs can require 6 width-4 target starts after first token.
        # Two boundary steps are free. Four starts span three intervals.
        starts = [np.arange(24) * 6000, np.arange(24) * 5000]
        self.assertTrue(check_width(25, 0.014998, starts, 4))
        self.assertFalse(check_width(25, 0.014999, starts, 4))
        self.assertFalse(check_width(25, 0.015, starts, 4))
        self.assertFalse(check_width(25, 0.00012, starts, 8))
        self.assertFalse(check_width(1, 0, starts, 4))
        with self.assertRaises(ValueError):
            check_width(500, 0.001, starts, 4)
        with self.assertRaises(ValueError):
            check_width(20, 0.1, starts, 0)

    def test_ambiguous(self):
        windows = [(1.2, 3.4, {}), (3.5, 6.9, {}), (8.0, 10.2, {})]
        rows = [(1, 256), (2, 512), (3, 768), (4, 1024), (8, 1280)]
        self.assertEqual(assign_holds(rows, windows, [2]), ([1024], 1))
        self.assertEqual(assign_holds(rows, windows, [1, 2]), ([512, 768, 1024], 1))
        self.assertEqual(assign_holds(rows, windows, [3]), ([1280], 0))

    def test_bootstrap(self):
        a = np.arange(1, 11, dtype=float).reshape(2, 5)
        self.assertEqual(paired(a, 1.1 * a), [10.0, 10.0, 10.0])
        with self.assertRaises(ValueError):
            paired(a, a[:, 1:])

    def test_inputs(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "r.gz"
            record = dict(
                phase="long2",
                kind="row",
                i=0,
                osl=100,
                isl=10,
                span=0.1,
                ttft=1.0,
                finish="stop",
                prompt="fake",
            )
            with gzip.open(p, "wt") as f:
                for _ in range(2):
                    print("PDBENCH", json.dumps(record), file=f)
            self.assertEqual(len(visible(p)), 1)
            record["span"] = 2.0
            with gzip.open(p, "at") as f:
                print("PDBENCH", json.dumps(record), file=f)
            with self.assertRaises(ValueError):
                visible(p)
            log = "[2026-02-01 00:00:00 TP0 PID1] Raiden pipeline room 1: this decode holds 256 tokens, receives 9 pages"
            with gzip.open(p, "wt") as f:
                print(log, file=f)
                print(log.replace("TP0", "TP1"), file=f)
            self.assertEqual(hold_records(p)[0][1], 256)
            with gzip.open(p, "at") as f:
                print(log, file=f)
            with self.assertRaises(ValueError):
                hold_records(p)


class Profile(unittest.TestCase):
    def test_extremes(self):
        ordinary = [[100, 100, i, i, 3, 100] for i in range(100, 200)]
        rows = ordinary + [
            [101, 0, 0, 2100, 1, 1],
            [100, 1, 80000, 70000, 2, 7],
            [99, 1, 0, 0, 1, 1],
        ]
        out = audit(rows)
        self.assertEqual(
            [
                out[k]
                for k in (
                    "short",
                    "short_positive",
                    "short_one_chunk",
                    "positive",
                    "short_full",
                )
            ],
            [2, 1, 1, 101, 1],
        )
        self.assertEqual(out["p90_without_short"], round(p90(np.arange(100, 200)), 5))
        lo, hi = out["all_short_assigned_extremes"]
        self.assertLess(lo, out["p90_without_short"])
        self.assertGreater(hi, out["p90_without_short"])
        with self.assertRaises(ValueError):
            audit(rows[-8:])
        with self.assertRaises(ValueError):
            p90(np.zeros(5))

    def test_read(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "m.jsonl"
            metrics = dict(
                output_sequence_length=dict(value=200, unit="tokens"),
                decode_duration=dict(value=0, unit="ms"),
                full_decode_duration=dict(value=1, unit="ms"),
                http_req_chunks_received=dict(value=1),
            )

            def record(phase, cancel):
                return json.dumps(
                    dict(
                        metadata=dict(benchmark_phase=phase, was_cancelled=cancel),
                        metrics=metrics,
                    )
                )

            p.write_text(
                "\n".join(
                    [
                        record("warmup", False),
                        record("profiling", True),
                        record("profiling", False),
                    ]
                )
            )
            self.assertEqual(list(read(p)), [(200, 0, 0, 0, 1, 1)])
            metrics["decode_duration"]["unit"] = "us"
            p.write_text(record("profiling", False))
            with self.assertRaises(ValueError):
                list(read(p))


if __name__ == "__main__":
    unittest.main()
