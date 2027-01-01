"""Tests for unambiguous scheduler queue timing."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from pp_decode_joins import decode, read, summarize


def event(**edits):
    x = dict(
        join_ns=4500000000,
        transfer_us=1500000,
        wait_us=1000000,
        arrival=2,
        admitted=1,
        running=1,
        waiting=3,
        prompt=42,
    )
    x.update(edits)
    return {k: str(v) for k, v in x.items()}


class TestDecodeJoin(unittest.TestCase):
    def test_phases_telescope(self):
        j = decode(event())
        self.assertEqual((j.send, j.queue, j.issue), (2, 3.5, 4.5))
        v = summarize([(0, j, SimpleNamespace(start=1, ttft=3.75), 3.75, 22)])
        self.assertEqual(v["mean"], [1, 1.5, 1, 0.25, 3.75, -0.25, 1, 1, 3, 22])
        self.assertAlmostEqual(v["waiting_share"], 1 / 3.75)
        self.assertEqual(summarize([]), {"n": 0})

    def test_zero_wait(self):
        j = decode(event(wait_us=0))
        self.assertEqual(j.queue, j.issue)

    def test_bad_clock(self):
        for k in (
            dict(transfer_us=5000000),
            dict(wait_us=-1),
            dict(prompt=0),
            dict(admitted=0),
            dict(transfer_us="nan"),
        ):
            with self.assertRaises(ValueError):
                decode(event(**k))

    def test_duplicate_room_is_ambiguous(self):
        with TemporaryDirectory() as d:
            p = Path(d, "sample")
            p.write_text(
                "".join(
                    json.dumps([room, ev, 4.5001, 4, fields]) + chr(10)
                    for room, ev, fields in [
                        ("1", "decode_join", event()),
                        ("1", "decode_join", event()),
                        ("2", "admit", {}),
                        ("2", "decode_join", event()),
                        ("3", "decode_join", {}),
                    ]
                )
            )
            values, err = read(p)
            self.assertEqual(values, {"1": None, "2": decode(event()), "3": None})
            self.assertEqual(err, dict(duplicates=1, invalid=1))
