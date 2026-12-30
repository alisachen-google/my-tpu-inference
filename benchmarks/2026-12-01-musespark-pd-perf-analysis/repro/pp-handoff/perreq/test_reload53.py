"""Test cache attribution and greedy cycle boundaries without private inputs."""

import json
from pathlib import Path
import tempfile
import unittest

import greedy_trace53 as trace
from reload53 import attribution


class Cycles(unittest.TestCase):
    def test_boundary(self):
        names = [trace.DRAFT, trace.TARGET, trace.VERIFY, trace.DRAFT]
        program = [
            (t, 12, label + "_split18_fwd")
            for t, label in zip((20, 40, 70, 100), names)
        ]
        self.assertEqual(trace.spans(program, 0, 112)[0], [(80, 12, 12, 12, 44)])
        self.assertFalse(trace.spans(program, 0, 111)[0])
        self.assertFalse(
            trace.spans(program[:1] + [(36, 1, "aux")] + program[1:], 0, 120)[0]
        )
        program[-1] = (50020, 12, program[-1][2])
        self.assertEqual(trace.spans(program, 0, 60000)[1]["long"], 1)


def request(t):
    return {
        "metadata": {
            "benchmark_phase": "profiling",
            "request_start_ns": t * 10**9,
            "request_end_ns": (t + 1) * 10**9,
            "x_correlation_id": "session",
        },
        "metrics": {
            "usage_prompt_tokens": {"value": 300 if t == 1 else 1024},
            "usage_prompt_cache_read_tokens": {"value": 0 if t == 1 else 768},
            "output_sequence_length": {"value": 256},
        },
    }


class Attribution(unittest.TestCase):
    def test_alignment(self):
        mapping = {
            1: dict(room=21, decision="a", policy="no_affinity"),
            3: dict(room=22, decision="a", policy="sticky"),
            6: dict(room=23, decision="b", policy="overloaded"),
        }
        with tempfile.TemporaryDirectory() as root:
            file = Path(root, "client")
            file.write_text(
                "".join(json.dumps(request(t)) + "\n" for t in (6, 1, 3, 12))
            )
            v = attribution(file, {"22": (0, 3, 512, 2)}, mapping)
            self.assertEqual(v["omitted"], 1)
            self.assertEqual(v["aligned"], 1)
            self.assertEqual(v["different"], 0)
            self.assertEqual(v["group"]["total"]["recv"], 2048)
            self.assertEqual(v["group"]["same"]["beyond_prev"], 1)
            self.assertEqual(v["group"]["same"]["output_span"], 212)
            self.assertEqual(v["group"]["switch"]["recent_bound"], 768)
            self.assertEqual(v["group"]["new"]["n"], 1)
            with self.assertRaises(AssertionError):
                attribution(file, {"22": (0, 3, 512, 2), "23": (0, 6, 512, 2)}, mapping)


if __name__ == "__main__":
    unittest.main()
