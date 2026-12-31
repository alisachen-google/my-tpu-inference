"""Compare propagation across eight real scheduler loops with mocked device work.

Run once per checkout with PYTHONPATH=python:.:test/registered/unit/hardware_backend/tpu.
The checked case spends CPU time on synthetic blocks. It measures propagation
and cannot predict serving throughput. Values include Python thread scheduling.
"""

import argparse
import statistics as st
import time
from types import SimpleNamespace as NS
from unittest.mock import patch

from test_pp_disagg_wave_multistage import (
    DisaggregationMode,
    Fabric,
    ForwardMode,
    BufferedHandoff,
    run_loops,
    stage,
)
from sglang_tpu.disaggregation.decode_dram_offload import dram_offload_hooks as h
from sglang_tpu.disaggregation.decode_dram_offload.stage_agreement import MARK
from sglang_tpu.disaggregation.decode_dram_offload.stage_prefill_ops import (
    PageByteCheck,
)

COUNT = 25
MIB = 2


def bench(with_bytes, buffered):
    fabric = Fabric(8)
    times = {}
    after = getattr(h, "_process_prefill_transfer_queue", None)

    def setup(rank):
        schedule = [ForwardMode.EXTEND] * (COUNT + 3)
        sched, _ = stage(
            fabric,
            rank,
            DisaggregationMode.PREFILL,
            schedule,
            handoff=BufferedHandoff(rank) if buffered else None,
            depth=5,
        )
        sched.disagg_prefill_bootstrap_queue.queue = []
        block = bytes([rank]) * 65536
        transfer = NS(layer_num=2, _mgr=NS(read_block_bytes=lambda layer, page: block))
        pool = NS(transfer=transfer)
        pages = list(range(8 * MIB))
        verifier = PageByteCheck(256)
        tokens = list(range(2048 * MIB))
        q = []

        def apply(v):
            step = fabric.steps[rank]
            q.append(step)
            if step >= COUNT:
                return
            assert v.all_of == {f"push?{step}"}
            t = time.perf_counter_ns()
            if with_bytes:
                verifier.record((None, None), tokens, pool, pages, "full")
            times[rank, step] = (t, time.perf_counter_ns())

        ext = h.PipelinePrefillOffloadExtension(
            workers=NS(cast=lambda rooms: {}, apply=apply, counters=lambda: {}),
            recall=NS(
                publish_settled_rooms=lambda rooms: None, _byte_check=None, stats={}
            ),
            push=NS(_tracer=None, stats={}),
            ballot=NS(
                decides=not rank,
                cast=lambda x: None,
                decide=lambda: (
                    {MARK + "push?" + str(fabric.steps[rank]): False}
                    if fabric.steps[rank] < COUNT
                    else {}
                ),
            ),
        )
        sched.tree_cache = ext

        def receive(owner):
            return fabric.receive(rank, "raw") if rank else {fabric.steps[rank]: True}

        def release(owner, rids_to_check):
            step = fabric.steps[rank]
            assert rids_to_check[step] is True and q == [step]
            q.clear()
            return []

        sched._pp_pd_get_prefill_transferred_ids = lambda: (
            h._get_prefill_transferred_ids(receive, sched)
        )
        sched.process_disagg_prefill_transfer_queue = lambda ids: (
            after(release, sched, ids) if after else release(sched, ids)
        )
        return sched

    schedulers = [setup(i) for i in range(8)]
    with patch.object(h, "_extension", lambda c: c):
        threads = run_loops(fabric, schedulers)
    assert not any(t.is_alive() for t in threads)
    assert not fabric.errors, fabric.errors
    assert len(fabric.done) == 8 and len(times) == COUNT * 8
    spans = []
    overlaps = 0
    for i in range(1, COUNT):
        rows = [times[r, i] for r in range(8)]
        spans.append((max(b for a, b in rows) - min(a for a, b in rows)) / 1e6)
        overlaps += sum(rows[r + 1][0] < rows[r][1] for r in range(7))
    print(
        "buffered",
        buffered,
        "after_send",
        bool(after),
        "MiB",
        MIB * int(with_bytes),
        "steps",
        len(spans),
        "median_ms",
        round(st.median(spans), 3),
        "adjacent_overlaps",
        overlaps,
        "of",
        len(spans) * 7,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mib", type=int, default=2, choices=[2, 16])
    args = parser.parse_args()
    MIB = args.mib
    COUNT = 25 if MIB == 2 else 13
    for b in (False, True):
        for w in (False, True):
            bench(w, b)
