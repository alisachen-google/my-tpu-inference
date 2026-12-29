"""CPU cost of the PP pipeline receive poll with no new native completions.

From the repo root with CPU test dependencies. This holds the number of
rooms fixed, has no distributed collectives and uses a stub native engine.
All times measure local thread CPU duration per scheduler iteration.
"""

import gc
import runpy
import statistics as st
import threading
import time
from types import SimpleNamespace as NS

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.runtime_context import get_context
from sglang_tpu.disaggregation.raiden.conn import RaidenKVManager
from sglang_tpu.disaggregation.raiden.receiver import RaidenKVReceiver

fix = runpy.run_path(
    "test/registered/unit/hardware_backend/tpu/test_raiden_pipeline.py"
)


def idle(*_):
    return []


def make(n, rank, interval, active):
    pipe = fix["transfer"](attn_tp_size=8, attn_tp_rank=rank)
    mgr = RaidenKVManager.__new__(RaidenKVManager)
    vars(mgr).update(vars(pipe.manager))
    pipe.manager = mgr
    mgr._pipeline = pipe
    mgr.dram_offload_channel = None
    mgr._completed_send = set()
    mgr._completed_recv = set()
    mgr._native_failed = set()
    mgr.chunked_transfer = False
    mgr._status_lock = threading.Lock()
    mgr.request_status = {}
    mgr.waiting_timeout = 600
    mgr.last_announcement_age = lambda _room: 0.0
    reports = NS(sent=[], received=[], failed=[])
    pipe.engine = NS(poll_stats_with_details=lambda: reports)
    pipe.side = None
    pollers = []
    for room in range(1, n + 1):
        req = fix["receive"]()
        armed = active and room % 2 == 0
        if not armed:
            req.sources.clear()
        req.accepted = armed
        pipe.receives[room] = req
        mgr.request_status[room] = (
            KVPoll.Transferring if armed else KVPoll.WaitingForInput
        )
        obj = RaidenKVReceiver.__new__(RaidenKVReceiver)
        obj.kv_mgr = mgr
        obj.bootstrap_room = room
        obj.conclude_state = None
        obj._started = armed
        obj.init_time = time.time()
        pollers.append(obj)
    sched = Scheduler.__new__(Scheduler)
    sched.scheduler_stage_metrics = None
    sched.enable_decode_hicache = False
    sched.enable_hisparse = False
    sched.tree_cache = NS(linker=None)
    sched.waiting_queue = []
    sched.disagg_decode_prealloc_queue = NS(
        retracted_queue=[],
        publish_pending_destinations=idle,
        move_resumed=idle,
        move_preallocated=idle,
    )
    counts = [0]

    def move(_dst):
        counts[0] += 1
        for rx in pollers:
            rx.poll()
        return []

    sched.disagg_decode_transfer_queue = NS(
        queue=pollers,
        resolve_deferred_releases=idle,
        publish_pending_metadata=idle,
        move_transferred=move,
    )
    with get_context().override_server_args(
        disaggregation_decode_polling_interval=interval
    ):
        for _ in range(interval):
            sched.process_decode_queue()
    assert counts[0] == 1 and all(rx.conclude_state is None for rx in pollers)
    return sched, counts


def measure(n, rank, active):
    intervals = [1, 2, 4]
    arms = [make(n, rank, k, active) for k in intervals]
    loops = max(80, 24000 // (n * n) // 4 * 4)
    samples = [[] for arm in arms]
    for trial in range(11):
        for i in [(trial + j) % 3 for j in range(3)]:
            sched, counts = arms[i]
            before = counts[0]
            with get_context().override_server_args(
                disaggregation_decode_polling_interval=intervals[i]
            ):
                t = time.thread_time_ns()
                for _ in range(loops):
                    sched.process_decode_queue()
                delta = time.thread_time_ns() - t
            assert counts[0] - before == loops // intervals[i]
            assert not sched.waiting_queue
            assert all(
                rx.conclude_state is None
                for rx in sched.disagg_decode_transfer_queue.queue
            )
            samples[i].append(delta / 1000 / loops)
    print(
        rank,
        int(active),
        n,
        *[round(st.median(row[2:]), 2) for row in samples],
        flush=True,
    )


if __name__ == "__main__":
    gc.disable()
    for rank in [0, 1]:
        for active in [True, False]:
            for n in [8, 16, 22, 28]:
                measure(n, rank, active)
