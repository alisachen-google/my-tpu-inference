"""Synthetic event streams for the PP stage offload audit."""

from datetime import datetime
import unittest

from pp_push_lengths51 import inspect


START = datetime(2026, 12, 29, 23, 59, 59)


def event(suffix, when=START, stage=0):
    return (
        f"[{when} PP{stage} PID41] [dram-offload-trace] ev=push_" + suffix + "\n"
    ).encode()


class TestLengths(unittest.TestCase):
    def test_derive_units_and_ignore_other_stages(self):
        logs = [
            event("proposed len=96"),
            event("proposed len=64"),
            event("proposed len=65", stage=1),
            event("begun len=96 pages=3 pushes_inflight=2"),
            event("done len=96 stored=1"),
            event("stale len=64 reason=leaf_evicted"),
        ]
        out = inspect(logs, START, 1, focus=64)
        self.assertEqual(out["page"], 32)
        self.assertEqual(out["events"]["stored_tokens"], 96)
        self.assertEqual(out["distinct"], 2)
        self.assertEqual(out["median"], 80)
        self.assertEqual(out["focus"][-1][2], "leaf_evicted")
        self.assertEqual(out["unaligned"], 0)

    def test_boundaries_and_repeated_lengths(self):
        midnight = datetime(2026, 12, 30)
        logs = [
            event("proposed len=32"),
            event("proposed len=32"),
            event("done len=8 stored=0"),
            event("begun len=32 pages=4 pushes_inflight=1"),
            event("proposed len=72", midnight),
        ]
        out = inspect(logs, START, 1)
        self.assertEqual(out["events"]["proposed"], 2)
        self.assertEqual(out["events"].get("stored", 0), 0)
        self.assertEqual(out["distinct"], 1)
        self.assertEqual(inspect(logs, START, 1.5)["distinct"], 2)

    def test_ambiguous_units_and_missing_data(self):
        logs = [
            event("proposed len=32"),
            event("begun len=32 pages=1 pushes_inflight=1"),
        ]
        for bad in (0, 2, 3):
            with self.assertRaises(ValueError):
                inspect(
                    logs + [event(f"begun len=32 pages={bad} pushes_inflight=1")],
                    START,
                    2,
                )
        with self.assertRaises(ValueError):
            inspect(logs[1:], START, 2)
        with self.assertRaises(ValueError):
            inspect(logs, START, 0)


if __name__ == "__main__":
    unittest.main()
