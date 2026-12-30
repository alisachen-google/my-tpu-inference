"""Test a sample of the model's decisions with the actual serving code.

Run as a pytest file, supplying length-only samples from idle_pass30.py via
JOIN_LENGTHS. The input is private. No workload keys or model output needed.
"""

import importlib.util
import json
import os
from collections import Counter
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "budget_test",
    Path("test/registered/unit/disaggregation/test_decode_prompt_budget.py"),
)
tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tests)


def test_replay():
    groups = Counter()
    for line in Path(os.environ["JOIN_LENGTHS"]).read_text().splitlines():
        state = json.loads(line)
        current, pending, expected, counters, mode, cfg = state
        groups[mode] += 1
        running = [tests.request(n) for n in current]
        waiting = [tests.request(p[0], str(i)) for i, p in enumerate(pending)]
        for r, (_, idle, passed) in zip(waiting, pending, strict=True):
            r.decode_join_idle_passes = idle
            r.decode_join_bypasses = passed
        joined, _, _ = tests.admit(running, waiting, **cfg)
        assert [int(r.rid) for r in joined] == expected
        assert [
            [r.decode_join_idle_passes, r.decode_join_bypasses] for r in waiting
        ] == counters
        for i, r in enumerate(waiting):
            assert r.init_next_round_input.call_count == (i in expected)
    print("decision counts", dict(groups))
    assert len(groups) >= 5 and min(groups.values()) >= 25
