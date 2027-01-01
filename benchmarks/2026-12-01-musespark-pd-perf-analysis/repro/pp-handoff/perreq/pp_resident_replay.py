"""Sensitivity replay for retaining the last Full victim during paged eviction.

Run in the offline TPU CPU-test environment. Actual Python tree and paged
allocator, one logical page per real page. Full only, serial service, one
mock host controller, one synthetic label per slot. There is no DMA timing.
"""

import argparse
import csv
import logging
import sys
from array import array
from collections import Counter

import test_hicache_write_back_copy_ahead as h
import torch
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator

from pp_logical_paths import PAGE, WIDTH, paths


def full_cache(
    *,
    kv_size: int = 64,
    page_size: int = 1,
) -> tuple[h.UnifiedRadixCache, PagedTokenToKVPoolAllocator]:
    h.set_global_server_args_for_scheduler(
        h.ServerArgs(model_path="dummy", page_size=page_size)
    )
    req_to_token_pool = h.ReqToTokenPool(
        size=8, max_context_len=128, device="cpu", enable_memory_saver=False
    )
    kv_pool = h.MHATokenToKVPool(
        size=kv_size,
        page_size=page_size,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=64,
        layer_num=2,
        device="cpu",
        enable_memory_saver=False,
    )
    kwargs = dict(
        size=kv_size,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=kv_pool,
        need_sort=False,
    )
    allocator = PagedTokenToKVPoolAllocator(page_size=page_size, **kwargs)
    params = h.CacheInitParams(
        disable=False,
        req_to_token_pool=req_to_token_pool,
        token_to_kv_pool_allocator=allocator,
        page_size=page_size,
        tree_slots=h.tree_slots_of((h.FULL,)),
        tree_core_backend="python",
    )
    return h.UnifiedRadixCache(params), allocator


class Slots:
    def __init__(self, n):
        self.free_list = list(range(n - 1, -1, -1))
        self.n = n
        self.used = set()

    def available_size(self):
        return len(self.free_list)

    def alloc(self, count):
        if count > len(self.free_list):
            return None
        assert count > 0
        ids = self.free_list[-count:]
        del self.free_list[-count:]
        assert not self.used.intersection(ids)
        self.used.update(ids)
        return torch.tensor(ids, dtype=torch.long)

    def free(self, ids):
        idx = ids.tolist()
        assert self.used.issuperset(idx) and len(set(idx)) == len(idx)
        self.used.difference_update(idx)
        self.free_list.extend(idx)
        assert len(self.used) + len(self.free_list) == self.n


class Controller(h._FakeRaidenController):
    def __init__(self, host_capacity, **kwargs):
        super().__init__(host_capacity=host_capacity, **kwargs)
        self.host = Slots(host_capacity)
        self.mem_pool_host.available_size = self.host.available_size
        self.hlabels = torch.zeros((host_capacity,), dtype=torch.long)
        self.counts = Counter()

    def write(self, device_indices, *a, **kw):
        host = super().write(device_indices, *a, **kw)
        if host is not None:
            self.hlabels[host] = self.dlabels[device_indices.long()]
            self.counts.update(writes=1, written=len(host) // WIDTH)
        return host

    def load(self, host_indices, node_id, extra_pools=None):
        assert not extra_pools
        ids = self.allocator.alloc(len(host_indices))
        assert ids is not None
        self.dlabels[ids.long()] = self.hlabels[host_indices.long()]
        self.ack_load_queue.append(
            h.HiCacheAck(
                start_event=h.NOOP_EVENT,
                finish_event=h._FakeFuture([]),
                node_ids=[node_id],
                num_tokens=len(ids),
            )
        )
        self.counts.update(reads=1, loaded=len(ids) // WIDTH)
        return ids


def widen(cache, counts, mode):
    """Compare a first oversized whole copy with a permanently wider window."""
    import re

    ca = cache._write_back_copy_ahead
    orig = ca._cover_full
    style, mult = re.fullmatch(
        r"(head|free|wide|latehead|latewide)(\d+)", mode
    ).groups()
    mult = int(mult)

    def cover(*, core, budget, window):
        cap = ca._caps[False]
        if budget != cap:
            return orig(core=core, budget=budget, window=window)
        maximum = mult * cap
        if style not in ("wide", "latewide"):
            full = cache.components[h.FULL]
            candidate = min(
                core.evictable_device_leaves,
                key=lambda n: (full._device_eviction_key(n), n),
                default=None,
            )
            if (
                candidate is None
                or candidate.backuped
                or len(candidate.key) <= cap
                or len(candidate.key) > maximum
            ):
                return orig(core=core, budget=budget, window=window)
            maximum = len(candidate.key)
            counts["eligible"] += 1
            if (
                style == "free"
                and cache.cache_controller.host.available_size() < maximum
            ):
                counts["insufficient"] += 1
                return orig(core=core, budget=budget, window=window)
        ca._caps[False] = maximum
        try:
            return orig(core=core, budget=maximum, window=window)
        finally:
            ca._caps[False] = cap

    ca._cover_full = cover


def select_ready(cache, mode):
    """CPU-only policies, without changing copy budgets or serving settings."""
    import re
    from heapq import nsmallest

    core = cache.tree_core
    full = cache.components[h.FULL]
    key = full._device_eviction_key
    evict = cache._evict
    if mode == "backed":
        full._device_eviction_key = lambda n: (not n.backuped, key(n))
        return
    if mode.startswith(("near", "match", "tight")):

        def before(params, **kw):
            count = int(re.fullmatch(r"(?:near|match|tight)(\d+)", mode)[1])
            need = params.num_tokens
            heads = nsmallest(
                count, core.evictable_device_leaves, key=lambda n: (key(n), n)
            )
            ready = set()
            if need > 0 and heads and not heads[0].backuped:
                for n in heads[1:]:
                    if (
                        not n.backuped
                        or n.write_through_pending_id is not None
                        or core.needs_incremental_component_backup(n.id)
                    ):
                        continue
                    if mode.startswith("tight") and len(n.key) > max(
                        need, len(heads[0].key)
                    ):
                        continue
                    if mode.startswith("match") and (
                        len(n.key) < need or len(n.key) > max(need, len(heads[0].key))
                    ):
                        continue
                    ready.add(n.id)
            if not ready:
                return evict(params, **kw)
            full._device_eviction_key = lambda n: (n.id not in ready, key(n))
            try:
                return evict(params, **kw)
            finally:
                full._device_eviction_key = key

        cache._evict = before
        return
    raise ValueError(mode)


def run(data, plan, dsize, hsize, tail, copy):
    cache, a = full_cache(kv_size=dsize * WIDTH, page_size=WIDTH)
    c = h._attach_write_back(
        cache,
        host_capacity=hsize * WIDTH,
        copy_ahead_tokens=copy * WIDTH,
        controller_cls=Controller,
    )
    c.allocator = a
    c.dlabels = torch.zeros(((dsize + 1) * WIDTH,), dtype=torch.long)
    cache.load_back_threshold = 1
    core = cache.tree_core
    counts = c.counts
    split = getattr(core, "split_acked_full_tail", None)

    def trim(n, q):
        if plan == "whole":
            return
        x = core.node_by_id(n)
        before = len(x.key)
        # Sensitivity only. The real branch has no tuning switches.
        if plan.startswith("floor"):
            step = int(plan[5:]) * WIDTH
            q = max(q, step)
            if before - q < step:
                return
        if plan.startswith("min"):
            step = int(plan[3:]) * WIDTH
            if q < step or before - q < step:
                return
        if plan.startswith("excess"):
            step = int(plan[6:]) * WIDTH
            if before - q < step:
                return
        split(n, q)
        if len(x.key) < before:
            counts.update(splits=1, kept=(before - len(x.key)) // WIDTH)

    if plan.startswith(("head", "free", "wide", "late")):
        widen(cache, counts, plan)
    elif plan.startswith(("backed", "near", "tight", "match")):
        select_ready(cache, plan)
    elif plan != "native":
        assert split is not None
        core.split_acked_full_tail = trim
    evict = cache._evict

    def count_evict(*a, **kw):
        counts["evictions"] += 1
        return evict(*a, **kw)

    cache._evict = count_evict
    timed = False
    for seq, (page_ids, profile, server) in enumerate(data):
        if profile and not timed:
            counts.clear()
            c.waits.clear()
            timed = True
        if not profile and timed:
            raise ValueError("warmup out of order")
        n = len(page_ids) * WIDTH
        values = torch.tensor(page_ids, dtype=torch.long).repeat_interleave(WIDTH)
        key = h.RadixKey(array("q", values.tolist()))

        def lookup(k):
            return cache.match_prefix(h.MatchPrefixParams(key=k))

        if copy and plan.startswith("late"):
            c.land_all()
        if copy:
            prev_ahead = counts["written"]
            cache.check_hicache_events()
            if not plan.startswith("late"):
                c.land_all()
                cache.check_hicache_events()
            counts["ahead"] += counts["written"] - prev_ahead
        hit = lookup(key)
        resident = hit.device_prefix_len
        host = cache.full_load_back_tokens(hit.last_host_node)
        assert resident + host <= n
        if host:
            assert cache.load_back(hit.last_host_node)
            cache.loading_check(finish_count=1)
            hit = lookup(key)
        total = hit.device_prefix_len
        assert total == resident + host
        counts.update(
            requests=1,
            prompt=n // WIDTH,
            device=resident // WIDTH,
            server_hit=int(server) // PAGE,
            hit=total // WIDTH,
            full_request=int(resident == n),
        )
        prev = cache.path_device_indices(hit.last_device_node)
        assert len(prev) == total
        if total:
            assert torch.equal(values[:total], c.dlabels[prev.long()]), (seq, total)
        if total == n:
            continue
        lock = cache.inc_lock_ref(hit.last_device_node).to_dec_params()
        missing = n - total
        need = missing - a.available_size()
        if need > 0:
            actual = cache.evict(h.EvictParams(num_tokens=need)).num_tokens_evicted
            assert actual >= need
            counts.update(expand_evictions=1, extra=(actual - need) // WIDTH)
        out = a.alloc(missing)
        assert out is not None and len(out) == missing
        c.dlabels[out.long()] = values[total:]
        slots = torch.cat((prev, out))
        cache.insert(h.InsertParams(key=key, value=slots, prev_prefix_len=total))
        cache.dec_lock_ref(hit.last_device_node, lock)
        if tail and n - tail * WIDTH > total:
            # Approximate a host-backed short tail over an idle Full prefix.
            # No SWA, recompute scheduling, latency or overlap is simulated.
            lookup(key[: n - tail * WIDTH])
        assert cache.full_evictable_size() + a.available_size() == dsize * WIDTH
        if seq % 3000 == 0:
            print("checked", seq, plan, flush=True, file=sys.stderr)
    counts["waits"] = len(c.waits)
    counts["sync"] = counts["written"] - counts["ahead"]
    assert counts["loaded"] == counts["hit"] - counts["device"]
    return {
        k: counts[k]
        for k in "requests prompt server_hit hit device reads loaded writes written expand_evictions extra splits kept full_request evictions waits ahead sync eligible insufficient".split()
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("--device", type=int, required=True, help="Full tokens")
    ap.add_argument("--host", type=int, required=True, help="Full tokens")
    ap.add_argument("--tail", type=int, default=8, help="boundary, in pages")
    ap.add_argument("--copy", type=int, default=0, help="copy budget, in pages")
    ap.add_argument(
        "--order", default="arrival", choices=["arrival", "middle", "first"]
    )
    ap.add_argument("--source", default="scaled", choices=["scaled", "raw"])
    ap.add_argument("--limit", default=0, type=int)
    ap.add_argument("--plans", default="whole,retain")
    args = ap.parse_args()
    h.copy_ahead_module.install(cache_cls=h.UnifiedRadixCache)
    logging.disable(logging.ERROR)
    torch.set_num_threads(1)
    data = list(paths(args.profile, args.order, args.limit, args.source))
    w = None
    for plan in args.plans.split(","):
        assert plan in ("native", "whole", "retain") or plan.startswith(
            (
                "floor",
                "min",
                "excess",
                "head",
                "free",
                "wide",
                "late",
                "backed",
                "near",
                "tight",
                "match",
            )
        )
        res = run(
            data, plan, args.device // PAGE, args.host // PAGE, args.tail, args.copy
        )
        row = dict(
            plan=plan,
            order=args.order,
            source=args.source,
            tail=args.tail,
            copy=args.copy,
            device_tokens=args.device,
            host_tokens=args.host,
            **res,
        )
        if w is None:
            w = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
            w.writeheader()
        w.writerow(row)
        sys.stdout.flush()
