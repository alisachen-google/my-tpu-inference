"""Boundaries of resident-KV soft moves and history reconstruction."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import math
import unittest

from pp_spill_threshold import decision, logged, spill


def sample(policy="sticky", dst="a"):
    return {
        "room": 1,
        "pool": "decode",
        "key": "turn",
        "policy": policy,
        "rejection": "primary:load" if policy == "fallback_overloaded" else None,
        "load_name": "decode_resident_kv",
        "decision": dst,
        "sampled_references": [["a", 3_000_000], ["b", 2_300_000]],
    }


class SoftThreshold(unittest.TestCase):
    def test_inclusive_absolute_strict_ratio(self):
        self.assertTrue(spill(1_000_000, 500_000, 60))
        self.assertFalse(spill(999_999, 0, 61))
        self.assertFalse(spill(1_000_000, 500_001, 60))
        self.assertFalse(spill(2_500_000, 2_000_000, 60))
        self.assertTrue(spill(2_500_001, 2_000_000, math.inf))
        self.assertFalse(spill(2_500_001, 2_000_000, 59.99))
        self.assertTrue(spill(2_500_001, 2_000_000, 59.99, cooldown=15))
        self.assertFalse(spill(2_500_001, 2_000_000, 60, ratio=1.3))

    def test_bad_values(self):
        for x in (-1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                spill(100, x, 60)
            with self.assertRaises(ValueError):
                spill(100, 10, 60, ratio=x)
        with self.assertRaises(ValueError):
            spill(100, 10, -1)

    def test_scores_follow_pin(self):
        record = sample("fallback_overloaded", "b")
        self.assertEqual(decision(record, "a"), (3_000_000, 2_300_000, True))
        record["sampled_references"].reverse()
        self.assertEqual(decision(record, "a"), (3_000_000, 2_300_000, True))
        self.assertEqual(
            decision(sample("sticky", "b"), "b"), (2_300_000, 3_000_000, False)
        )
        self.assertIsNone(decision(sample("fallback_no_affinity"), None))

    def test_missing_and_ambiguous(self):
        for old in ("b", None):
            with self.assertRaises(ValueError):
                decision(sample("sticky", "a"), old)
        for refs in ([], [["a", 10], ["a", 20]], [["x", 42], ["y", 34]]):
            with self.assertRaises(ValueError):
                decision(dict(sample(), sampled_references=refs), "a")
        with self.assertRaises(ValueError):
            decision(
                dict(sample("fallback_overloaded", "b"), rejection="guardrail"), "a"
            )

    def test_history_keeps_observed_clock_across_day(self):
        steps = [
            ("2026-12-31 23:59:57,001", sample("fallback_no_affinity")),
            ("2026-12-31 23:59:58,002", sample("fallback_overloaded", "b")),
            ("2027-01-01 00:00:15,002", sample("sticky", "b")),
        ]
        lines = [
            f"[{stamp}] routing decision "
            + json.dumps(dict(row, room=n), separators=(",", ":"))
            for n, (stamp, row) in enumerate(steps)
        ]
        with TemporaryDirectory() as temp:
            f = Path(temp, "router.log")
            f.write_text("\n".join(lines))
            history = logged(f)
            self.assertIsNone(history["0"])
            self.assertEqual(history["1"][-1], math.inf)
            self.assertAlmostEqual(history["2"][-1], 17)
            f.write_text("\n".join(lines + lines))
            with self.assertRaises(ValueError):
                logged(f)


if __name__ == "__main__":
    unittest.main()
