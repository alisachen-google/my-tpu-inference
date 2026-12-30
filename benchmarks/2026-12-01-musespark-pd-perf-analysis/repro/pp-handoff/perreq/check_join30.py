"""Replay ready requests on the serving branch's actual decode admission path.

From a checkout containing the prompt budget and the per-stream charge,
pass a private length file from active_set30.py through JOIN_LENGTHS.
This is a decision test, not a prediction of TPU timing.
"""

import importlib.util
import json
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

spec = importlib.util.spec_from_file_location(
    "admission_test",
    Path("test/registered/unit/disaggregation/test_decode_prompt_budget.py"),
)
impl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(impl)


def req(tokens, i, rank, restoring=False):
    return SimpleNamespace(
        rid=f"r{i}",
        origin_input_ids=range(tokens),
        output_ids=range(33 + 4 * rank),
        kv=SimpleNamespace(
            restore_done_event=object() if restoring else None, kv_committed_len=None
        ),
        init_next_round_input=Mock(),
    )


def test_fifo_and_progress():
    path = Path(os.environ["JOIN_LENGTHS"])
    traces = json.loads(path.read_bytes())
    tested = blocked = freed = 0
    for label, batches in traces.items():
        results = Counter()
        for width in (3, 5, 6):
            if width == 3:
                cap, floor, limit, charge = 3, 2, 655360, 0
            else:
                cap, floor, limit, charge = 6, 4, 2490368, 262144
            for lens in batches.get(str(width), []):
                assert all(v > 0 for v in lens) and len(lens) == width
                denied = sum(lens) + width * charge > limit
                tested += 1
                results[width, "tested"] += 1
                if denied:
                    blocked += 1
                    results[width, "blocked"] += 1
                for rank in (0, 1):
                    running = [req(v, i, rank) for i, v in enumerate(lens[:-1])]
                    waiting = [
                        req(lens[-1], width, rank, True),
                        req(16, width + 1, rank),
                    ]

                    def attempt(residents):
                        users, restore, retire = impl.admit(
                            residents,
                            waiting,
                            cap=cap,
                            budget=limit,
                            floor=floor,
                            row_cost=charge,
                            ready={id(waiting[0])},
                        )
                        assert not retire.called
                        assert restore.call_count == int(bool(users))
                        assert all(a is b for a, b in zip(users, waiting))
                        return users

                    got = attempt(running)
                    if denied:
                        assert not got
                        for r in waiting:
                            r.init_next_round_input.assert_not_called()
                        # A continuously ready long head retains priority
                        # over its short successor. Completions eventually
                        # open a row under the floor, even for an oversized head.
                        first = attempt(running[: floor - 1])
                        assert first and first[0] is waiting[0]
                        if not rank:
                            freed += 1
                    else:
                        expected = 1 + int(
                            width < cap
                            and sum(lens) + 16 + (width + 1) * charge <= limit
                        )
                        assert len(got) == expected
                    waiting[0].init_next_round_input.assert_called_once()
        print(
            label, [(w, results[w, "blocked"], results[w, "tested"]) for w in (3, 5, 6)]
        )
    assert freed == blocked > 0 and tested > blocked
    print("checked decisions", tested, "pairs, deferred and admitted on release", freed)
