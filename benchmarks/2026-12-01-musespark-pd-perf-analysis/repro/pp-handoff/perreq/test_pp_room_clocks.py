"""Synthetic checks for PP8 request and queue analyses."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from pp_queue_clocks import sample
from pp_room_clocks import record
from pp_room_phases import events, interval
from pp_route_bracket import bounded_routes
from pp_route_pressure import prior
from pp_tail_pairs import tail

STAMP = b"2026-12-31T09:00:00.500000000-08:00 stdout F [2026-12-31 17:00:00 "
ENTRY = b"PP0 PID1] [dram-offload-trace] ev=admit room=55 sid=test prompt=4096 device=1024 host=2048"


class TestRoomClocks(unittest.TestCase):
    def test_cri_zone_and_fields(self):
        room, ev, t, stamp, fields = record(STAMP + ENTRY)
        self.assertEqual((room, ev, t - stamp), ("55", "admit", 0.5))
        self.assertEqual(fields, dict(prompt="4096", device="1024", host="2048"))

    def test_join_is_tp_zero_only(self):
        line = (
            STAMP
            + b"TP0 PID12] [dram-offload-trace] ev=decode_join room=4 arrival=5 prompt=128 join_ns=1000000 transfer_us=50 wait_us=10 running=3 admitted=1 waiting=2"
        )
        room, ev, _, _, fields = record(line)
        self.assertEqual((room, ev), ("4", "decode_join"))
        self.assertEqual(
            fields,
            dict(
                arrival="5",
                prompt="128",
                join_ns="1000000",
                transfer_us="50",
                wait_us="10",
                running="3",
                admitted="1",
                waiting="2",
            ),
        )
        for old in (b"TP1", b"PP0"):
            self.assertIsNone(record(line.replace(b"TP0", old)))

    def test_rank_and_role(self):
        self.assertIsNone(record(STAMP + ENTRY.replace(b"PP0", b"PP1")))
        self.assertIsNone(record(STAMP + ENTRY.replace(b"PP0", b"TP0")))
        self.assertIsNone(record(STAMP + ENTRY.replace(b"room=55", b"room=0")))
        self.assertIsNone(record(STAMP + ENTRY.replace(b"admit", b"store_offer")))
        self.assertEqual(
            record(
                STAMP + ENTRY.replace(b"admit", b"store_offer").replace(b"PP0", b"TP0")
            )[1],
            "store_offer",
        )

    def test_duplicate_marker(self):
        with TemporaryDirectory() as d:
            p = Path(d, "events")
            p.write_text(3 * (json.dumps(record(STAMP + ENTRY)) + "\n"))
            self.assertIsNone(events(p)["55"]["admit"])

    def test_phases(self):
        np.testing.assert_allclose(
            interval(1, 10, [1.1, 2, 3, 7], 0), [0.1, 0.9, 1, 4, 4]
        )
        self.assertIsNone(interval(1, 10, [1.1, 2, 1.99, 7], 0))
        clipped = interval(1, 10, [1.1, 2, 1.99, 11.01], 0.02)
        self.assertTrue(np.all(clipped >= 0))
        self.assertAlmostEqual(sum(clipped), 10)
        self.assertIsNone(interval(1, 10, [1.1, 2, 3, 11.2], 0.02))
        with self.assertRaises(ValueError):
            interval(1, 3, [1.2, np.nan, 1.8, 2], 0)

    def test_preceding_gauge(self):
        self.assertIsNone(prior([2, 7, 11], 2, 9))
        self.assertIsNone(prior([2, 7, 11], 6, 3))
        self.assertEqual(prior([2, 7, 11], 7, 5), 0)
        self.assertEqual(prior([2, 7, 11], 9, 2), 1)
        self.assertEqual(prior([2, 7, 11], 12, 2), 2)

    def test_queue_line(self):
        line = (
            STAMP
            + b"TP0 PID31] Decode batch, #running-req: 4, #full token: 2056, full token usage: 0.00, #prealloc-req: 7, #transfer-req: 3, #retracted-req: 0, cuda graph: False, #queue-req: 9"
        )
        self.assertEqual(sample(line)[1:], (4, 2056, 7, 3, 0, 9))
        self.assertIsNone(sample(line.replace(b"TP0", b"TP1")))

    def test_opt_in_route_clock(self):
        with TemporaryDirectory() as d:
            f, r = Path(d, "turn"), Path(d, "log")
            data = dict(
                x_correlation_id="abc",
                request_start_ns=1_000_000_000,
                request_end_ns=2_000_000_000,
            )
            f.write_text(json.dumps(dict(metadata=data)) + "\n")
            r.write_text(
                '[1970-01-01 00:00:01,500] {"room":4,"key":"abc","pool":"decode"}\n'
            )
            base = bounded_routes(f, r)
            timed = bounded_routes(f, r, include_time=True)
            self.assertEqual(timed[1.0].pop("decision_ns"), 1_500_000_000)
            self.assertEqual(timed, base)

    def test_two_chunks(self):
        first = "0 1 1024 1024 0 0 344 0 0 1024 F".split()
        last = "1 1 344 0 0 0 0 0 1 1024 C".split()
        self.assertTrue(tail(first, last))
        last[6] = "1"
        self.assertFalse(tail(first, last))
        last[6] = "0"
        last[10] = "M"
        self.assertFalse(tail(first, last))
