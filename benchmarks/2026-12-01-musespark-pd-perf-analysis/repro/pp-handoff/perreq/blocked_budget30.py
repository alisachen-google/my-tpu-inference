"""Time device admission under a full metadata table or request pool.

Use the CPU FULL/SWA fixture from the serving checkout. Run with
PYTHONPATH=python:.:test/registered/unit/mem_cache and pass the parent
checkout. Native traffic and handshake are stubbed. Admission and its
window/token budget routines are unmodified, with LPF ordering enabled.
"""

import argparse
import gc
import importlib.util
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from test_swa_cap import DecodeRequest, DecodeWorld, TestSWACapAnchorReclaim, move
from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.runtime_context import get_context


def before(tree):
    src = tree / "python/sglang/srt/disaggregation/decode.py"
    spec = importlib.util.spec_from_file_location(
        "sglang.srt.disaggregation.budget_baseline", src
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.DecodePreallocQueue.move_preallocated


def run(t, old, limit, running, live, count, reps):
    world = DecodeWorld(full_tokens=8192, swa_tokens=4096)
    q = t._pd_decode_queue(world)

    def req(n, ready):
        r = t._req([n] * 256)
        return DecodeRequest(req=r, kv_receiver=None, waiting_for_input=ready)

    q.scheduler.running_batch.reqs = [req(i + 1000, False).req for i in range(running)]
    transfer = q.transfer_queue.queue
    move([req(i + 100, False) for i in range(live)], transfer)
    move([req(i + 1, limit != "handshake") for i in range(count)], q.queue)
    q.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
        available_size=lambda: 0 if limit == "metadata" else 1
    )
    q.req_to_token_pool = SimpleNamespace(
        available_size=lambda: 0 if limit == "pool" else 1
    )
    methods = [old, DecodePreallocQueue.move_preallocated]

    def once(i):
        got = methods[i](q, transfer)
        assert got == ([], []) and len(q.queue) == count and len(transfer) == live

    with (
        t._pd_decode_config(),
        get_context().override_server_args(schedule_policy="lpf"),
    ):
        assert q._uses_swa_reservation()
        for i in range(2):
            seen = []
            raw = q._window_aware_allocatable_token_budgets

            def calls(*args, **kw):
                seen.append(1)
                return raw(*args, **kw)

            q._window_aware_allocatable_token_budgets = calls
            once(i)
            assert len(seen) == int(i == 0 and count > 0), (limit, i, seen)
            q._window_aware_allocatable_token_budgets = raw
        times = [[], []]
        rng = random.Random(30)
        for step in range(18):
            if step % 2 == 0:
                order = [0, 1]
                rng.shuffle(order)
            else:
                order.reverse()
            for idx in order:
                start = time.thread_time_ns()
                for _ in range(reps):
                    once(idx)
                times[idx].append((time.thread_time_ns() - start) / reps / 1e3)
        a, b = [statistics.median(x[2:]) for x in times]
        print(
            "BUDGET",
            limit,
            running,
            live,
            count,
            round(a, 2),
            round(b, 2),
            round(100 * (b / a - 1), 2),
            sum(x > y for x, y in zip(times[0][2:], times[1][2:])),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--reps", type=int, default=120)
    opt = p.parse_args()
    torch.set_num_threads(1)
    t = TestSWACapAnchorReclaim()
    old = before(opt.parent)
    gc.disable()
    for u in [
        ("metadata", 1, 4, 9),
        ("metadata", 3, 16, 9),
        ("pool", 2, 13, 10),
        ("pool", 5, 16, 15),
        ("pool", 8, 16, 24),
        ("handshake", 3, 4, 6),
        ("empty", 3, 4, 0),
    ]:
        run(t, old, *u, opt.reps)
