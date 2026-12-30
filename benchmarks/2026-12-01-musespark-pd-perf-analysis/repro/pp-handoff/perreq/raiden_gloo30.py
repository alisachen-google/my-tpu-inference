"""Time two ordinary Raiden queues on eight CPU Gloo ranks.

Run from a serving checkout with PYTHONPATH=python:. and pass the exact
parent checkout as the positional argument. Native engine completions are
stubbed. Both queues use the same eight-rank Gloo group.
"""

import argparse
import datetime
import gc
import importlib.util
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from raiden_wait30 import build
from sglang.srt.disaggregation import utils

CASES = [
    (1, 0),
    (4, 0),
    (16, 0),
    (16, 2),
    (16, 9),
    (16, 20),
    (16, 34),
    (21, 24),
    (8, 80),
]
ARMS = ("base", "packed")


def load(base):
    path = base / "python/sglang/srt/disaggregation/utils.py"
    spec = importlib.util.spec_from_file_location("before_poll_utils", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.poll_and_all_reduce


def make_case(rank, active, pending, old):
    rs = build(rank, active, pending)
    pre, live = rs[:pending], rs[pending:]
    mgr = live[0].kv_mgr
    pipe = mgr._pipeline
    engine = pipe.engine
    original = engine.poll_stats_with_details
    expected = [int(mgr.request_status[r.bootstrap_room]) for r in rs]
    poll_and_all_reduce = old

    def select(key):
        nonlocal poll_and_all_reduce
        poll_and_all_reduce = old if key == "base" else utils.poll_and_all_reduce

    def once():
        first = poll_and_all_reduce(pre, dist.group.WORLD) if pending else []
        last = poll_and_all_reduce(live, dist.group.WORLD)
        return first, last

    expected_native = (
        active if hasattr(pipe, "awaiting_decode_pages") else active + pending
    )

    def check(key):
        select(key)
        counts = []

        def call():
            counts.append(1)
            return original()

        engine.poll_stats_with_details = call
        reductions = [0]
        all_reduce = dist.all_reduce

        def reduce(*args, **kwargs):
            reductions[0] += 1
            return all_reduce(*args, **kwargs)

        dist.all_reduce = reduce
        try:
            a, b = once()
        finally:
            dist.all_reduce = all_reduce
        engine.poll_stats_with_details = original
        assert a + b == expected and all(r.conclude_state is None for r in rs)
        assert len(counts) == expected_native
        assert reductions[0] == sum(
            2 if key == "base" else 1 + (n > 24) for n in (pending, active) if n
        )
        assert not mgr._failed and not mgr._completed_recv

    return select, once, check


def run(rank, url, options, old):
    available = sorted(os.sched_getaffinity(0))
    # Prefer two cores per rank including the sibling threads on a split-SMT host.
    if len(available) >= 32 and len(available) % 2 == 0:
        cpus = {available[rank], available[8 + rank]}
        cpus.update(c + len(available) // 2 for c in tuple(cpus))
        if cpus.issubset(available):
            os.sched_setaffinity(0, cpus)
    elif len(available) >= 16:
        os.sched_setaffinity(0, {available[rank], available[8 + rank]})
    dist.init_process_group(
        "gloo",
        init_method=url,
        rank=rank,
        world_size=8,
        timeout=datetime.timedelta(seconds=90),
    )
    try:
        assert utils.envs.SGLANG_DISAGGREGATION_POLL_CHECK_COUNT.get()
        gc.disable()
        rng = random.Random(options.seed)
        for active, waiting in CASES:
            select, once, check = make_case(rank, active, waiting, old)
            samples = {k: [] for k in ARMS}
            for key in ARMS:
                check(key)
            for block in range(options.blocks + 2):
                if block % 2 == 0:
                    order = list(ARMS)
                    rng.shuffle(order)
                else:
                    order = order[::-1]
                elapsed = np.empty((len(ARMS), options.reps), dtype=np.int64)
                for index, arm in enumerate(order):
                    select(arm)
                    dist.barrier()
                    for rep in range(options.reps):
                        begin = time.perf_counter_ns()
                        once()
                        elapsed[index, rep] = time.perf_counter_ns() - begin
                dist.all_reduce(torch.from_numpy(elapsed), op=dist.ReduceOp.MAX)
                if rank == 0 and block >= 2:
                    for index, arm in enumerate(order):
                        samples[arm].append(elapsed[index] * 1e-3)
            for key in ARMS:
                check(key)
            if rank == 0:
                for arm in ARMS:
                    s = np.array(samples[arm])
                    p50, p90 = np.percentile(s, [50, 90])
                    before = np.array(samples["base"])
                    diff = np.median(s, axis=1) - np.median(before, axis=1)
                    print(
                        "QUEUE",
                        active,
                        waiting,
                        arm,
                        round(float(p50), 2),
                        round(float(p90), 2),
                        round(float(np.median(diff)), 2),
                        int((diff < 0).sum()),
                        flush=True,
                    )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--seed", type=int, default=30)
    parser.add_argument("--reps", type=int, default=24)
    parser.add_argument("--blocks", type=int, default=16)
    args = parser.parse_args()
    assert args.blocks >= 2 and args.blocks % 2 == 0 and args.reps >= 1
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(1)
    old = load(args.parent)
    with tempfile.TemporaryDirectory() as tmp:
        store = Path(tmp, "group").as_uri()
        torch.multiprocessing.start_processes(
            run, (store, args, old), nprocs=8, start_method="fork"
        )
