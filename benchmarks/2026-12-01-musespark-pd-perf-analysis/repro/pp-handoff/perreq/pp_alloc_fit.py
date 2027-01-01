"""Compare fixed-order D admissions with and without size-aware FULL eviction.

The real eviction walk gets a KVDemand. The CPU pool reports allocator
progress from the live tree's ledger, so the safety quota can be much larger
than the request. Durations are CPU harness costs, never TPU latency estimates.
"""

from __future__ import annotations

import argparse
import importlib.util
import gc
import json
from contextlib import ExitStack
from pathlib import Path
from time import thread_time_ns
from unittest.mock import patch

import torch
from dual98 import cp, fixture, replay
from pp_window_order import WindowOrder
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand


class Shortfall(WindowOrder):
    def __init__(self, arm, stack):
        super().__init__("lru", stack)
        self.arm = arm
        self.full_ns = []
        self.raw = 0
        self.collected = 0
        self.stamp = None

    def _collection(self, phase, info):
        if phase == "start":
            self.stamp = thread_time_ns()
        elif self.stamp is not None:
            self.collected += thread_time_ns() - self.stamp
            self.stamp = None

    def bind(self, cache, ps, stats):
        super().bind(cache, ps, stats)
        hooks = cp.dram_offload_hooks
        comp = cache.components[cp.ComponentType.FULL]
        original = cache.evict
        tree = cache.tree_core
        assert tree.is_write_back and not tree.session_orders_device

        def install(owner, name, implementation):
            fn = getattr(owner, name)
            self.stack.enter_context(
                patch.object(owner, name, lambda *a, **kw: implementation(fn, *a, **kw))
            )

        if self.arm != "stock":
            install(type(comp), "_evict_device_next_node", hooks._decode_next_leaf)
        if self.arm in ("fit", "parent"):
            install(type(cache), "evict_pool_shortfalls", hooks._decode_pool_shortfalls)

        start_size = 0

        def available():
            return start_size - cache.full_evictable_size()

        def measure(params):
            nonlocal start_size
            if params.num_tokens <= 0:
                return original(params)
            start_size = cache.full_evictable_size()
            need = params.num_tokens
            demand = KVDemand(full_tokens=need)
            gc0 = self.collected
            t = thread_time_ns()
            result = (
                original(params)
                if self.arm == "direct"
                else cache.evict_pool_shortfalls(demand)
            )
            duration = thread_time_ns() - t
            self.raw += duration
            self.full_ns.append(max(0, duration - (self.collected - gc0)))
            freed = available()
            assert freed == result.num_tokens_evicted
            stats["excess"] += max(freed - need, 0) // ps
            return result

        self.stack.enter_context(
            patch.object(
                cache.token_to_kv_pool_allocator, "owner_available_size", available
            )
        )
        self.stack.enter_context(patch.object(cache, "evict", measure))


def run(group, params, arm, base):
    with ExitStack() as stack:
        policy = Shortfall(arm, stack)
        if arm == "parent":
            from sglang_tpu.disaggregation.decode_dram_offload.decode_leaf_order import (
                DecodeLeafOrder,
            )

            stack.enter_context(
                patch.object(DecodeLeafOrder, "select", params.original.select)
            )
        gc.callbacks.append(policy._collection)
        stack.callback(gc.callbacks.remove, policy._collection)
        stats, rows = replay(
            group,
            params.full,
            params.window,
            True,
            params.ps,
            params.limit,
            True,
            window_policy=policy,
        )
        costs = dict(rows)
        if base is None:
            base = costs
        assert costs.keys() == base.keys()
        stats["saved"] = sum(max(base[k] - v, 0) for k, v in costs.items())
        stats["extra"] = sum(max(v - base[k], 0) for k, v in costs.items())
        stats["larger"] = sum(v > base[k] for k, v in costs.items())
        stats["smaller"] = sum(v < base[k] for k, v in costs.items())
        for limit in [256, 512, 1024]:
            stats[f"n{limit}"] = sum(v >= limit for v in costs.values())
            stats[f"pages{limit}"] = sum(v for v in costs.values() if v >= limit)
        assert len(policy.full_ns) == stats.get("full_calls", 0) + 1
        # dual98 checks the empty tree with one final, untimed drain.
        times = sorted(policy.full_ns[:-1])
        stats["cpu_us"] = round(sum(times) / 1000)
        stats["inclusive_with_drain_us"] = round(policy.raw / 1000)
        for pct in (50, 90, 99):
            stats[f"cpu_p{pct}_us"] = (
                times[int((len(times) - 1) * pct / 100)] // 1000 if times else 0
            )
        assert len(times) == stats.get("full_calls", 0)
        return stats, costs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("full", type=int)
    p.add_argument("window", type=int)
    p.add_argument("--ps", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument(
        "--parent",
        type=Path,
        help="trusted prior checkout with identical allocator and wrappers",
    )
    p.add_argument("--check-direct", action="store_true")
    p.add_argument("--check-quota", action="store_true")
    params = p.parse_args()
    baseline = "stock"
    if params.parent:
        assert not params.check_quota
        path = (
            params.parent
            / "sglang_tpu/disaggregation/decode_dram_offload/decode_leaf_order.py"
        )
        spec = importlib.util.spec_from_file_location("previous_order", path)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        params.original = old.DecodeLeafOrder
        baseline = "parent"
    torch.set_num_threads(1)
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=params.ps)
    )
    for worker, group in enumerate(json.loads(params.data.read_bytes())):
        ref = {}
        arms = [baseline, "fit"]
        if params.check_quota:
            arms.append("quota")
        if params.check_direct:
            arms.append("direct")
        for cycle in range(params.rounds):
            stats = {}
            for arm in arms if not cycle % 2 else reversed(arms):
                result, costs = run(group, params, arm, ref.get(baseline))
                assert ref.setdefault(arm, costs) == costs
                stats[arm] = result
            if params.check_quota:
                assert ref["stock"] == ref["quota"]
            if params.check_direct:
                assert ref["direct"] == ref["fit"]
            print(json.dumps(dict(worker=worker, cycle=cycle, stats=stats)), flush=True)


if __name__ == "__main__":
    main()
