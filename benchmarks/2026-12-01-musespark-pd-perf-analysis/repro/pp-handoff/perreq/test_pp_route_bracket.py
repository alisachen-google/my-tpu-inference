"""Offline timing checks on artificial clocks, no live request material."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pp_route_bracket import assignment, bounded_routes


class RouteTest(unittest.TestCase):
    def test_precision_and_key(self):
        rows = [("a", 1_999_999, 2_500_000), ("b", 2_000_000, 2_900_000)]
        history = {"a": [(1_000_000, "A")], "b": [(1_000_000, "B")]}
        self.assertEqual(assignment(rows, history), {0.001999999: "A"})

    def test_one_decision_for_two_requests(self):
        rows = [("z", 1, 9_000_000), ("z", 2, 11_000_000)]
        self.assertEqual(assignment(rows, {"z": [(5_000_000, "A")]}), {})

    def test_duplicate_float_start(self):
        stamp = 1_800_000_000_000_000_000
        rows = [("a", stamp, stamp + 10), ("b", stamp + 1, stamp + 10)]
        self.assertEqual(
            assignment(rows, {"a": [(stamp, "A")], "b": [(stamp, "B")]}), {}
        )

    def test_extra_terminal_decision_and_repeated_assignment(self):
        rows = [("a", 0, 10_000_000), ("a", 20_000_000, 30_000_000)]
        choices = [(0, "first"), (20_000_000, "second"), (40_000_000, "drain")]
        self.assertEqual(
            assignment(rows, {"a": choices}), {0.0: "first", 0.02: "second"}
        )
        choices.append((21_000_000, "also second"))
        self.assertEqual(assignment(rows, {"a": choices}), {0.0: "first"})

    def test_real_line_format_without_content(self):
        with TemporaryDirectory() as folder:
            log, profile = Path(folder) / "router.log", Path(folder) / "requests.jsonl"
            profile.write_text(
                json.dumps(
                    {
                        "metadata": {
                            "request_start_ns": 1_000_000_000,
                            "request_end_ns": 2_000_000_000,
                            "x_correlation_id": "a",
                        },
                        "metrics": {"time_to_first_token": {"value": 125.0}},
                    }
                )
                + "\n"
            )
            log.write_text(
                "".join(
                    '[1970-01-01 00:00:01,%03d] mock {"room":%d,"key":"a","pool":"%s"}\n'
                    % (t, i, p)
                    for i, (t, p) in enumerate(
                        [(90, "prefill"), (111, "decode"), (126, "decode")]
                    )
                )
            )
            chosen = bounded_routes(profile, log)
            self.assertEqual(chosen[1.0]["room"], 1)

    def test_reversed_window(self):
        with self.assertRaises(ValueError):
            assignment([("z", 1, 0)], {})
