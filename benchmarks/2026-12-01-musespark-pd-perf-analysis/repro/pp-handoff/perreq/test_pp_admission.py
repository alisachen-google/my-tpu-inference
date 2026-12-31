"""Synthetic PP0 schedule and FIFO overlap checks."""

from unittest import TestCase
import numpy as np
from pp_admission_clocks import record, first
from pp_admission_stages import match
from pp_admission_wave import bands, occupancy, summarize

LINE = b"2026-12-31T16:00:00.143020Z stderr F [2026-12-31 16:00:00 PP0 PID1] Recompute diag: rid=a isl=5120 waited=1.0s full_kv_hit=1024 swa_branch=None host_promised=256 host_loaded=256 prefix=1024 uncached=4096 running=0 queue=3"
ROW = (11.005, 0.005, 5120, 1.0, 1024, 256, 256, 1024, 4096, 0, 3)
GAP = dict(begin=2.0, end=3.0, svc=1.0, tokens=4096, slot=12, tail=0.25, host_gap=0.75)


class TestAdmission(TestCase):
    def test_numeric(self):
        rid, t = record(LINE)
        self.assertEqual(rid, b"a")
        self.assertAlmostEqual(t[1], 0.14302, places=5)
        self.assertEqual(t[2:], ROW[2:])
        self.assertIsNone(record(LINE.replace(b" PP0", b" PP7")))
        with self.assertRaises(ValueError):
            record(LINE.replace(b"isl=5120", b"isl=5199"))

    def test_continuation(self):
        tail = (12.0, 0.0, 5120, 2.0, 1024, 0, 0, 1280, 3840, 0, 2)
        self.assertEqual(first([(1, tail), (1, ROW)]), [ROW])
        self.assertEqual(first([(1, ROW), (1, ROW)]), [])
        self.assertEqual(len(first([(1, ROW), (2, ROW)])), 2)

    def test_link(self):
        a = (10.0, 13.0, 5120, 4096)
        self.assertAlmostEqual(match({1: a}, [ROW], 0.06)[1][0], 1.005)
        self.assertFalse(match({1: a, 2: a}, [ROW], 0.06))
        self.assertFalse(match({1: a}, [ROW, ROW], 0.06))
        self.assertFalse(match({1: a}, [ROW], 0.002))
        self.assertFalse(match({1: (10.0, 10.5, 5120, 4096)}, [ROW], 0.06))
        self.assertFalse(match({1: (10.0, 13.0, 5120, 4097)}, [ROW], 0.06))

    def test_partition(self):
        p = bands([GAP])
        np.testing.assert_allclose(
            occupancy(p, 1.2, 3.0), [0.8, 0.0, 0.25, 0.0, 0.5, 0.25, 1, 4096, 1.8]
        )
        np.testing.assert_allclose(occupancy(p, 1.4, 1.4), np.zeros(9))
        self.assertIsNone(occupancy(p, 0.7, 1.6))
        with self.assertRaises(ValueError):
            occupancy(p, 2.0, 1.0)
        with self.assertRaises(ValueError):
            bands([GAP, GAP])

    def test_tail_cap(self):
        p = bands([dict(GAP, tail=0.9)])
        np.testing.assert_allclose(
            occupancy(p, 2.0, 3.0)[:6], [0.0, 0.0, 0.75, 0.0, 0.0, 0.25]
        )

    def test_session(self):
        d = {(1, 0): np.array([2.0, 3.0]), (1, 1): np.array([4.0, 5.0])}
        y = {k: r + 4 for k, r in d.items()}
        s = summarize(list(d), d, y)
        self.assertEqual(s["sessions"], 1)
        self.assertEqual(s["n"], 2)
        np.testing.assert_allclose(s["ci"], 4.0)
