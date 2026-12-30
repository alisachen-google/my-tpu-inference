"""CPU time per scheduler pass with no newly settled pipeline transfers.

Run from the candidate checkout with PYTHONPATH=python:. and pass the
parent checkout as the argument. The parent and candidate must differ
only in how the manager handles a drain. The same receiver objects and
native stub are used in alternating order. There is no collective or TPU.
"""
import argparse
import gc
import importlib.util
import statistics
import sys
import time
from pathlib import Path

from raiden_wait30 import build


def measure(parent):
    path = Path(parent, "sglang_tpu/disaggregation/raiden/conn.py")
    spec = importlib.util.spec_from_file_location("base_manager", path)
    baseline = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = baseline
    spec.loader.exec_module(baseline)
    gc.disable()
    for rank in (0, 1):
        for live, wait in [(3, 0), (10, 0), (15, 0), (15, 9), (20, 0)]:
            receivers = build(rank, live, wait)
            mgr = receivers[0].kv_mgr
            engine = mgr._pipeline.engine
            reals = [
                baseline.RaidenKVManager._drain_engine_serialized.__get__(mgr),
                mgr._drain_engine_serialized,
            ]
            expected = [mgr.request_status[r.bootstrap_room] for r in receivers]
            original = engine.poll_stats_with_details
            calls = []

            def count():
                calls.append(1)
                return original()

            engine.poll_stats_with_details = count
            counts = []
            for func in reals:
                calls.clear()
                mgr._drain_engine_serialized = func
                assert [r.poll() for r in receivers] == expected
                counts.append(len(calls))
            assert counts[0] == counts[1] and counts[0] in (live, live + wait)
            print("calls", *counts)
            engine.poll_stats_with_details = original
            samples = [[], []]
            n = max(64, 960 // live)
            for k in range(18):
                for j in (k % 2, 1 - k % 2):
                    mgr._drain_engine_serialized = reals[j]
                    start = time.thread_time_ns()
                    for _ in range(n):
                        for r in receivers:
                            r.poll()
                    elapsed = time.thread_time_ns() - start
                    samples[j].append(elapsed / (n * 1000))
                    assert [r.poll() for r in receivers] == expected
            assert all(r.conclude_state is None for r in receivers)
            x, y = [v[2:] for v in samples]
            a, b = statistics.median(x), statistics.median(y)
            wins = sum(i > j for i, j in zip(x, y, strict=True))
            print(
                "PAIR",
                rank,
                live,
                wait,
                round(a, 2),
                round(b, 2),
                round(100 * (b / a - 1), 2),
                wins,
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent")
    measure(parser.parse_args().parent)
