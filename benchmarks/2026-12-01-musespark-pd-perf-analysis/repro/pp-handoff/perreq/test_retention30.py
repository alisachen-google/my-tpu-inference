import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from retention30 import groups, incomplete_sources, report


class TestRetention(unittest.TestCase):
    def test_filter_and_group(self):
        def turn(n, p=100, o=5):
            return SimpleNamespace(new=n, ttft=n * 0.25, prompt=p, output=o)

        keys = [("c", i, "trace") for i in range(4)]
        before = {k: ("same", 120) for k in keys}
        a = dict.fromkeys(keys, turn(20))
        b = dict(zip(keys, [turn(10), turn(9, 106), turn(9, 100, 6), turn(10, 105)]))
        with patch("retention30.history", side_effect=[(a, before), (b, before)]):
            rows = groups("a", "b")
        self.assertEqual(len(rows["all"]), 2)
        x = report(rows["both older"])
        self.assertEqual(x["pairs"], 2)
        self.assertEqual(x["source traces"], 1)
        self.assertEqual(x["delta sum"], 20)
        self.assertEqual(x["mean delta CI"], [10, 10])
        self.assertEqual(x["TTFT CI"], [2.5, 2.5])

    def test_no_overlap(self):
        with patch(
            "retention30.history",
            side_effect=[
                ({"a": SimpleNamespace(start=1, end=2)}, {}),
                ({"a": SimpleNamespace(start=2, end=3)}, {}),
            ],
        ):
            with self.assertRaisesRegex(ValueError, "do not overlap"):
                groups("a", "b", common=True)

    def test_incomplete_source(self):
        def sample(tag, phase, cancelled=False, output=0):
            return json.dumps({
                "metadata": {
                    "source_trace_id": tag, "benchmark_phase": phase,
                    "was_cancelled": cancelled,
                },
                "metrics": {
                    "input_sequence_length": {"value": 1025},
                    "output_sequence_length": {"value": output},
                    "time_to_first_token": {"value": 15},
                },
            })

        lines = [
            sample("a", "warmup"), sample("b", "profiling", True),
            sample("c", "profiling", output=4), sample("d", "profiling"),
            sample("d", "profiling", output=7),
        ]
        with patch("builtins.open", return_value=io.StringIO("\n".join(lines))):
            self.assertEqual(incomplete_sources("records"), {"d"})
