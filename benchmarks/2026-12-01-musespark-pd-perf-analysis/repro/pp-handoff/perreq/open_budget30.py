"""Compare real CPU FULL/SWA preallocation on matched fresh caches.

Run from the candidate with the same environment as blocked_budget30.py.
The CPU fixture patches alloc_extend, handshake and metadata delivery.
Time only move_preallocated. Require the same destination rows and KV
availability for every sample, including a deliberately tight pool.
"""

import argparse
import gc
import random
import statistics
import time
from pathlib import Path

import torch
from blocked_budget30 import (
    DecodePreallocQueue,
    DecodeRequest,
    DecodeWorld,
    TestSWACapAnchorReclaim,
    before,
    get_context,
    move,
)


def sample(t, method, rows, pending, size):
    w = DecodeWorld(full_tokens=size, swa_tokens=4096)
    q = t._pd_decode_queue(w)
    q.scheduler.running_batch.reqs = [t._req([1000 + j] * 256) for j in range(rows)]
    transfer = q.transfer_queue.queue
    move(
        [
            DecodeRequest(
                req=t._req([j + 1] * 256), kv_receiver=None, waiting_for_input=True
            )
            for j in range(pending)
        ],
        q.queue,
    )
    start = time.thread_time_ns()
    done, failed = method(q, transfer)
    us = (time.thread_time_ns() - start) / 1000
    assert not failed and len(done) == len(transfer)
    assert len(q.queue) == pending - len(done)
    assert q._send_kv_metadata.call_count == len(done)
    state = (
        tuple((d.req.rid, int(d.req.kv.req_pool_idx)) for d in done),
        tuple(d.req.rid for d in q.queue.items()),
        w.allocator.full_available_size(),
        w.allocator.swa_available_size(),
    )
    return us, state


def compare(t, methods, rows, pending, size, blocks, reps, seed):
    rng = random.Random(seed)
    times = [[], []]
    with (
        t._pd_decode_config(),
        get_context().override_server_args(schedule_policy="lpf"),
    ):
        for s in range(blocks + 2):
            data = [[], []]
            for step in range(reps):
                if step % 2 == 0:
                    order = [0, 1]
                    rng.shuffle(order)
                else:
                    order.reverse()
                states = []
                for i in order:
                    us, state = sample(t, methods[i], rows, pending, size)
                    states.append(state)
                    data[i].append(us)
                assert states[0] == states[1], states
                admitted = len(states[0][0])
                assert admitted == (0 if size < 256 else pending), states
            for i in range(2):
                times[i].append(statistics.median(data[i]))
            gc.collect()
    a, b = [statistics.median(m[2:]) for m in times]
    print(
        "OPEN",
        rows,
        pending,
        size,
        admitted,
        round(a, 2),
        round(b, 2),
        round(100 * (b / a - 1), 2),
        sum(x > y for x, y in zip(times[0][2:], times[1][2:])),
        blocks,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--blocks", type=int, default=16)
    p.add_argument("--seed", type=int, default=30)
    args = p.parse_args()
    torch.set_num_threads(1)
    t = TestSWACapAnchorReclaim()
    methods = [before(args.parent), DecodePreallocQueue.move_preallocated]
    gc.disable()
    for item in [(1, 1, 8192), (3, 3, 8192), (5, 1, 128)]:
        compare(t, methods, *item, args.blocks, args.reps, args.seed)
