"""Validate rejection, page boundaries, missing holds and paired replay inputs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from shape_export93 import shapes
from shape_summary93 import load


class CheckInputs(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.f = Path(d.name) / "rows"

    def write(self, rows):
        self.f.write_text("".join(json.dumps(x) + "\n" for x in rows))

    def area(self, ps, holds, routes=None):
        self.write(
            [
                dict(
                    metadata=dict(
                        benchmark_phase="profiling", request_start_ns=i * 10**9
                    ),
                    metrics=dict(
                        usage_prompt_tokens=dict(value=p),
                        output_sequence_length=dict(value=12),
                    ),
                )
                for i, p in enumerate(ps)
            ]
        )
        events = {str(i): (1, 0, h, npages) for i, (h, npages) in holds.items()}
        routing = {
            i: dict(room=room)
            for i, room in enumerate(routes if routes is not None else range(len(ps)))
        }
        with patch(
            "shape_export93.analyze", return_value=(None, self.f, events, routing)
        ):
            return shapes("test", None, None, 256, 2047)

    def test_page_boundaries(self):
        counts, rows = self.area(
            [4095, 4096, 4097, 4098], {0: (2048, 8), 1: (1792, 9), 2: (2048, 9)}
        )
        np.testing.assert_array_equal(
            rows, [[4095, 12, 2048], [4096, 12, 1792], [4097, 12, 2048], [4098, 12, 0]]
        )
        self.assertEqual(counts["cap"], 2)
        self.assertEqual(counts["held"], 3)

    def test_invalid_rows(self):
        counts, rows = self.area(
            [4094, 4096, 4097, 4097, 0, 1000],
            {0: (2048, 8), 1: (256, 16), 2: (2048, 8), 3: (257, 15)},
            range(5),
        )
        self.assertEqual(len(rows), 0)
        for key, n in [
            ("past_window", 2),
            ("bad_size", 2),
            ("empty", 1),
            ("unmapped", 1),
        ]:
            self.assertEqual(counts[key], n)

    def test_reject_duplicate(self):
        with self.assertRaises(ValueError):
            self.area([4095, 4095], {}, [0, 0])

    def test_stress_coverage(self):
        row = dict(i=0, shape=[4096, 12, 2048], excess=0)
        extra = dict(row, excess=1792)
        self.write([row, extra])
        a, b = load(self.f)
        self.assertEqual((a, b), ({0: row}, {0: extra}))
        self.write([row])
        with self.assertRaises(AssertionError):
            load(self.f)
        self.write([row, extra, row])
        with self.assertRaises(ValueError):
            load(self.f)
        self.write([row, dict(extra, shape=[4096, 13, 2048])])
        with self.assertRaises(AssertionError):
            load(self.f)


if __name__ == "__main__":
    unittest.main()
