"""Alternating in-process measurements of the pipeline receiver group.

Run from the serving tree with its CPU test dependencies. Use PYTHONPATH=python:.
There is no network, collective or TPU work. Each pass is on the same room
objects, with empty native completions and no cache pages read or written.
"""

import gc
import statistics
import time
from types import SimpleNamespace

from raiden_interval29 import make
from sglang.srt.disaggregation import utils
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.decode_hicache_mixin import (
    HiCacheRestoreGatedKVReceiver,
    HiCacheRestoreResult,
)


def scalar(receivers):
    assert utils.envs.SGLANG_TEST_DISAGG_FAILURE_PROB.get() == 0
    return [int(r.poll()) for r in receivers]


def paired(rank, n, active, gated):
    sched, _ = make(n, rank, 1, True)
    raw = sched.disagg_decode_transfer_queue.queue
    mgr = raw[0].kv_mgr
    pipe = mgr._pipeline
    source = pipe.receives[2].sources
    assert source
    for i, r in enumerate(raw):
        r._started = i < active
        req = pipe.receives[r.bootstrap_room]
        req.accepted = r._started
        req.sources = source if r._started else {}
        mgr.request_status[r.bootstrap_room] = (
            KVPoll.Transferring if r._started else KVPoll.WaitingForInput
        )
    group = raw
    if gated:
        group = [
            HiCacheRestoreGatedKVReceiver(
                SimpleNamespace(
                    kv_receiver=r, hicache_restore_status=HiCacheRestoreResult.PENDING
                )
            )
            for r in raw
        ]
    expected = [mgr.request_status[r.bootstrap_room] for r in raw]
    methods = [scalar, utils._poll_with_failure_injection]
    original = pipe.engine.poll_stats_with_details
    calls = []

    def count():
        calls.append(1)
        return original()

    pipe.engine.poll_stats_with_details = count
    for fn, expected_polls in zip(methods, (n, max(1, active))):
        calls.clear()
        assert fn(group) == expected
        assert len(calls) == expected_polls
    pipe.engine.poll_stats_with_details = original
    samples = [[], []]
    reps = max(16, 1024 // n)
    for k in range(18):
        for idx in [1, 0] if k % 2 else [0, 1]:
            fn = methods[idx]
            start = time.thread_time_ns()
            for _ in range(reps):
                result = fn(group)
            us = (time.thread_time_ns() - start) / (reps * 1000)
            assert result == expected
            if k >= 2:
                samples[idx].append(us)
    a, b = map(statistics.median, samples)
    print(
        rank,
        n,
        active,
        int(gated),
        n,
        max(1, active),
        round(a, 2),
        round(b, 2),
        round(100 * (b / a - 1), 2),
        flush=True,
    )


if __name__ == "__main__":
    gc.disable()
    print(
        "rank rooms started gated scalar_drains batched_drains scalar_us batched_us delta_pct"
    )
    for i in (0, 1):
        for n, k in (
            (4, 0),
            (8, 2),
            (12, 0),
            (12, 2),
            (12, 6),
            (12, 12),
            (16, 8),
            (20, 4),
        ):
            paired(i, n, k, True)
        paired(i, 12, 2, False)
