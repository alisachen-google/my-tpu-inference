"""Synthetic data only. Set PYTHONPATH to the reviewed inferencex-e2e checkout."""

import json
import tempfile
import unittest
from pathlib import Path

from agentx_p90_36 import analyze, summarize


def row(ttft, duration, count, itl=None, **metadata):
    metrics = {
        "request_latency": {"value": duration},
        "time_to_first_token": {"value": ttft},
        "output_sequence_length": {"value": count},
        "inter_token_latency": {"value": itl},
    }
    return {"metrics": metrics, "metadata": metadata}


class TestAgentP90(unittest.TestCase):
    def test_short_turn_still_contributes_to_e2e(self):
        data = [row(2000, 2000, 1), row(100, 1000, 10, 100)]
        result = summarize(data)
        self.assertAlmostEqual(result["decode_p90"], 10)
        self.assertAlmostEqual(result["e2e_norm_p90"], 1 / 1.81)
        self.assertEqual(result["tail_missing_itl"], 1)
        self.assertEqual(result["tail_also_slow_itl"], 0)
        self.assertAlmostEqual(result["e2e_if_half_ttft"], 1 / 0.9095)
        self.assertAlmostEqual(result["e2e_if_decode_10pct_less_time"], 1 / 1.8091)

    def test_error_filter_and_match(self):
        valid = row(100, 300, 3, 100, benchmark_phase="profiling")
        invalid = [
            row(9000, 9000, 1, was_cancelled=True),
            row(1000, 9000, 8, 1, error="failed"),
            row(4000, 9000, 5, 1, benchmark_phase="warmup"),
        ]
        expected = dict(requests=1, p90=10, mean_ttft_ms=100, errors=1)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "profile.jsonl")
            path.write_text("".join(json.dumps(r) + "\n" for r in invalid + [valid]))
            result = analyze(path, expected)
            self.assertAlmostEqual(result["e2e_norm_p90"], 10)
            self.assertEqual(result["tail_also_slow_itl"], 1)
            for name in expected:
                with self.subTest(column=name), self.assertRaises(ValueError):
                    analyze(path, {**expected, name: 17})

    def test_no_usable_latency(self):
        for data in [[], [row(None, 200, 2, 100)], [row(500, 200, 2, 100)], [row(100, 200, 1)]]:
            with self.assertRaises(ValueError):
                summarize(data)


if __name__ == "__main__":
    unittest.main()
