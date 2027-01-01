"""Scaled serial replay of Full and SWA traffic, with disjoint CPU labels.
No model execution. The active allocation and tree implementations are real.
"""

import argparse
import hashlib
import struct
import csv
import logging
import sys
from array import array
from collections import Counter
from unittest.mock import patch

import torch
from pp_blocked_tail import (
    FULL,
    SWA,
    TpuPagedTokenToKVPoolAllocator,
    TpuSRTPlatform,
    h,
    swa,
)
from pp_logical_paths import PAGE, WIDTH, paths
from pp_resident_replay import Slots, select_ready
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    _evict_swa_for_device_alloc,
)

WINDOW = 8 * WIDTH


def build(d, sw, policy="lru", settings=None):
    h.set_global_server_args_for_scheduler(
        h.ServerArgs(model_path="dummy", page_size=WIDTH)
    )
    request = h.ReqToTokenPool(
        size=8, max_context_len=16384, device="cpu", enable_memory_saver=False
    )
    kv = h.SWAKVPool(
        size=d,
        size_swa=sw,
        page_size=WIDTH,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=4,
        full_attention_layer_ids=[1],
        swa_attention_layer_ids=[0],
        device="cpu",
    )
    with patch.object(swa, "current_platform", TpuSRTPlatform()):
        a = h.SWATokenToKVPoolAllocator(
            size=d,
            size_swa=sw,
            page_size=WIDTH,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=kv,
            need_sort=False,
        )
    assert isinstance(a.full_attn_allocator, TpuPagedTokenToKVPoolAllocator)
    c = h.UnifiedRadixCache(
        h.CacheInitParams(
            disable=False,
            req_to_token_pool=request,
            token_to_kv_pool_allocator=a,
            page_size=WIDTH,
            sliding_window_size=WINDOW,
            tree_slots=h.tree_slots_of((FULL, SWA), window=WINDOW),
            tree_core_backend="python",
            eviction_policy=policy,
            eviction_policy_config=settings,
        )
    )
    return c, a


class Host(Slots):
    reclaim = None

    def alloc(self, count):
        if count == 0:
            return torch.empty(0, dtype=torch.long)
        ids = super().alloc(count)
        if ids is None and self.reclaim is not None:
            self.reclaim(count)
            ids = super().alloc(count)
        return ids


class Moves(h._FakeRaidenController):
    def __init__(self, host_capacity, swa_host_capacity):
        super().__init__(
            host_capacity=host_capacity, swa_host_capacity=swa_host_capacity
        )
        self.host = Host(host_capacity)
        self.swa_host = Host(swa_host_capacity)
        self.mem_pool_host.available_size = self.host.available_size
        self.labels = [
            torch.zeros((n,), dtype=torch.long)
            for n in [host_capacity, swa_host_capacity]
        ]
        self.counts = Counter()

    def transfer(self, ix, device, host, to_host):
        assert len(device) == len(host) and len(host) % WIDTH == 0
        tag = ["full", "window"][ix] + ("_written" if to_host else "_read")
        self.counts[tag] += len(host) // WIDTH
        if to_host:
            self.labels[ix][host.long()] = self.cache_kv[ix][device.long()]
        else:
            self.cache_kv[ix][device.long()] = self.labels[ix][host.long()]

    def write(
        self, device_indices, priority=None, node_id=-1, extra_pools=None, flush=True
    ):
        out = super().write(device_indices, priority, node_id, extra_pools, flush)
        if out is None:
            self.counts["declined"] += 1
            return None
        self.transfer(0, device_indices, out, True)
        for tr in extra_pools or ():
            assert tr.name == h.PoolName.SWA
            if tr.device_indices is not None:
                self.transfer(1, tr.device_indices, tr.host_indices, True)
        self.counts["writes"] += 1
        if not len(device_indices):
            self.counts["window_only_writes"] += 1
        return out

    def load(self, host_indices, node_id, extra_pools=None):
        a = self.alloc
        out = a.full_attn_allocator.alloc(len(host_indices))
        assert out is not None
        self.transfer(0, out, host_indices, False)
        for tr in extra_pools or ():
            assert tr.name == h.PoolName.SWA and tr.device_indices is None
            tr.device_indices = a.swa_attn_allocator.alloc(len(tr.host_indices))
            if tr.device_indices is None:
                _evict_swa_for_device_alloc(self.cache, len(tr.host_indices))
                tr.device_indices = a.swa_attn_allocator.alloc(len(tr.host_indices))
            assert tr.device_indices is not None, (
                "window",
                len(tr.host_indices),
                a.swa_available_size(),
            )
            self.transfer(1, tr.device_indices, tr.host_indices, False)
        self.ack_load_queue.append(
            h.HiCacheAck(
                start_event=h.NOOP_EVENT,
                finish_event=h._FakeFuture([]),
                node_ids=[node_id],
                num_tokens=len(out),
            )
        )
        self.counts["reads"] += 1
        if not len(host_indices):
            self.counts["only_window"] += 1
        if extra_pools:
            self.counts["with_window"] += 1
        return out


def run(
    data,
    d,
    sw,
    host,
    ws,
    copy,
    mode,
    policy="lru",
    settings=None,
    *,
    before_access=None,
    verify_steps=False,
):
    policy, _, tier = policy.partition("@")
    cache, a = build(d, sw, policy, settings)
    if tier:
        # Diagnostic ablation only. Both walks are reachable with the same
        # visit bookkeeping. Change the Full order on exactly one tier.
        assert tier in ("host", "device")
        from sglang.srt.mem_cache.evict_policy import LRUStrategy

        core = cache.tree_core
        comp = cache.components[FULL]
        assert not core.session_orders_device and not cache.enable_session_radix_cache
        if policy in ("lfu", "slru"):
            assert core._frequency_eviction
        if tier == "device":
            comp.session_ref_eviction_strategy = LRUStrategy().get_priority
        else:
            comp.session_ref_eviction_strategy = core.eviction_strategy.get_priority
            core.eviction_strategy = LRUStrategy()
    c = h._attach_write_back(
        cache,
        host_capacity=host,
        swa_host_capacity=ws,
        copy_ahead_tokens=copy * WIDTH,
        controller_cls=Moves,
    )
    cache.load_back_threshold = 1
    c.alloc = a
    c.cache = cache

    def reclaim(size):
        c.counts["reclaims"] += 1
        cache.evict_host(size, SWA)

    c.swa_host.reclaim = reclaim
    c.cache_kv = [torch.zeros((n + WIDTH,), dtype=torch.long) for n in (d, sw)]
    if mode.removeprefix("late") != "native":
        select_ready(cache, mode)
    wkey = next(iter(a.sub_pool_roles()[1]))
    counts = c.counts
    timed = False

    if verify_steps:
        sequence = hashlib.sha256()
        payloads = hashlib.sha256()

    def lookup(key):
        return cache.match_prefix(h.MatchPrefixParams(key=key))

    def check(hit, values):
        slots = cache.path_device_indices(hit.last_device_node)
        n = hit.device_prefix_len
        assert len(slots) == n
        if verify_steps:
            payloads.update(struct.pack("<q", n))
            payloads.update(slots.numpy().tobytes())
        if n:
            assert torch.equal(c.cache_kv[0][slots.long()], values[:n]), (
                "full",
                seq,
                n,
            )
            w = a.translate_loc_from_full_to_swa(slots[-WINDOW:])
            if verify_steps:
                payloads.update(w.numpy().tobytes())
            assert w.min() >= WIDTH, ("missing", seq, n, w.min())
            assert torch.equal(
                c.cache_kv[1][w.long()], values[max(0, n - WINDOW) : n]
            ), ("swa", seq, n)
        return slots

    for seq, (ids, profile, prior) in enumerate(data):
        if profile and not timed:
            counts.clear()
            c.waits.clear()
            timed = True
        if seq % 1000 == 0:
            print("step", seq, mode, file=sys.stderr, flush=True)
        if before_access is not None:
            before_access(seq, cache)
        n = len(ids) * WIDTH
        v = torch.tensor(ids, dtype=torch.long).repeat_interleave(WIDTH)
        key = h.RadixKey(array("q", v.tolist()))
        b = counts["full_written"]
        if copy:
            if mode.startswith("late"):
                c.land_all()
            cache.check_hicache_events()
            if not mode.startswith("late"):
                c.land_all()
                cache.check_hicache_events()
            assert cache._write_back_copy_ahead._caps[False] == (
                copy * WIDTH - copy * WIDTH // 4
            )
        counts["ahead"] += counts["full_written"] - b
        hit = lookup(key)
        node0 = cache.tree_core.node_by_id(hit.best_match_node)
        validated_len = 0
        while node0 is not cache.tree_core.root_node:
            validated_len += len(node0.key)
            node0 = node0.parent
        resident = hit.device_prefix_len
        full_depth = hit.full_kv_hit_length
        first_branch = (
            hit.swa_branching_seqlen if hasattr(before_access, "checkpoints") else None
        )
        if hit.host_hit_length or any(hit.window_host_hit_lengths.values()):
            assert cache.load_back(hit.last_host_node), (
                "load",
                seq,
                resident,
                hit.host_hit_length,
            )
            cache.loading_check(finish_count=1)
            hit = lookup(key)
        prev = check(hit, v)
        total = len(prev)
        assert total == validated_len, (total, validated_len)
        if before_access is not None and hasattr(before_access, "after_match"):
            before_access.after_match(
                seq,
                n // WIDTH,
                resident // WIDTH,
                total // WIDTH,
                counts,
                full_depth // WIDTH,
            )
        counts.update(
            requests=1,
            prompt=n // WIDTH,
            hit=total // WIDTH,
            device=resident // WIDTH,
            server_hit=prior // PAGE,
        )
        stops = [n] if n > total else []
        if (
            stops
            and before_access is not None
            and hasattr(before_access, "checkpoints")
        ):
            stops = before_access.checkpoints(total, n, first_branch, full_depth)
        for bound in stops:
            assert total < bound <= n and bound % WIDTH == 0
            lock = cache.inc_lock_ref(hit.last_device_node).to_dec_params()
            missing = bound - total
            extra = 0
            if bound == n and hasattr(before_access, "extra_end"):
                extra = before_access.extra_end(n)
            tail = min(missing, WINDOW + extra)
            need = max(0, missing - a.full_available_size())
            wneed = max(0, tail - a.swa_available_size())
            if need or wneed:
                cache.evict(
                    h.EvictParams(num_tokens=need, window_num_tokens={wkey: wneed})
                )
            out = a.full_attn_allocator.alloc(missing)
            win = a.swa_attn_allocator.alloc(tail)
            assert out is not None and win is not None, ("room", seq, need, wneed)
            a.set_full_to_swa_mapping(out[-tail:], win)
            c.cache_kv[0][out.long()] = v[total:bound]
            c.cache_kv[1][win.long()] = v[bound - tail : bound]
            result = cache.insert(
                h.InsertParams(
                    key=key if bound == n else key[:bound],
                    swa_branching_seqlen=first_branch
                    if first_branch == bound
                    else None,
                    value=torch.cat([prev, out]),
                    prev_prefix_len=total,
                    component_evicted_seqlens={SWA: max(0, bound - WINDOW - extra)},
                )
            )
            cache.dec_lock_ref(hit.last_device_node, lock)
            if bound == first_branch:
                assert result.swa_branch_inserted
            post = lookup(key if bound == n else key[:bound])
            assert post.device_prefix_len == bound, (
                "post",
                seq,
                n,
                post.device_prefix_len,
                total,
            )
            prev = check(post, v[:bound])
            total, hit = bound, post
        assert cache.full_evictable_size() + a.full_available_size() == d, (
            "full",
            seq,
            d,
            cache.full_evictable_size(),
            a.full_available_size(),
        )
        if verify_steps:
            sequence.update(
                struct.pack(
                    "<14q",
                    seq,
                    int(profile),
                    n,
                    resident,
                    total,
                    a.full_available_size(),
                    a.swa_available_size(),
                    len(c.waits),
                    counts["reads"],
                    counts["full_read"],
                    counts["window_read"],
                    counts["writes"],
                    counts["full_written"],
                    counts["window_written"],
                )
            )
    counts["waits"] = len(c.waits)
    counts["sync"] = counts["full_written"] - counts["ahead"]
    return dict(
        mode=mode,
        **(
            dict(sequence=sequence.hexdigest(), payload_slots=payloads.hexdigest())
            if verify_steps
            else {}
        ),
        **{
            k: counts[k]
            for k in "requests prompt server_hit hit device reads full_read window_read writes full_written window_written ahead sync waits declined reclaims only_window with_window window_only_writes".split()
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("--device", type=int, default=5032960)
    ap.add_argument("--swa", type=int, default=419840)
    ap.add_argument("--host", type=int, default=10937600)
    ap.add_argument("--window-host", type=int, default=1562624)
    ap.add_argument("--copy", type=int, default=128)
    ap.add_argument("--order", default="arrival")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--plans", default="native,preferMixed")
    args = ap.parse_args()
    h.copy_ahead_module.install(cache_cls=h.UnifiedRadixCache)
    logging.disable(logging.ERROR)
    torch.set_num_threads(1)
    data = list(paths(args.profile, args.order, args.limit))
    w = None
    for plan in args.plans.split(","):
        row = run(
            data,
            *[
                x // PAGE * WIDTH
                for x in (args.device, args.swa, args.host, args.window_host)
            ],
            args.copy,
            plan,
        )
        if w is None:
            w = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
            w.writeheader()
        w.writerow(row)
        sys.stdout.flush()
