"""Offline pressure replay. All requests, page contents and paths are synthetic.

Construct two branches with pinned host descendants and exercise the real
FULL + SWA paged extend path on CPU. Use stable page labels in the mock
host transfer to check the logical order of every slot across a split.
A passing label check establishes mapping integrity, not TPU readback.
"""

import csv
import logging
import sys
from array import array
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import test_hicache_write_back_copy_ahead as h
import torch
from sglang.srt.mem_cache.allocation import alloc_paged_token_slots_extend
from sglang.srt.mem_cache.allocator import swa
from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator
from sglang_tpu.tpu_platform import TpuSRTPlatform
from test_hicache_write_back_copy_ahead import (
    FULL,
    SWA,
    EvictParams,
    InsertParams,
    MatchPrefixParams,
    RadixKey,
    UnifiedRadixCache,
    _attach_write_back,
    _node,
    copy_ahead_module,
)

PATHS = ((133120, 127744, 35840), (262400, 29440, 5376))
FREE = 5120
WINDOW_FREE = 161280
PAGE = 256
NEED = 6896


def build(kv_size, page):
    h.set_global_server_args_for_scheduler(
        h.ServerArgs(model_path="dummy", page_size=page)
    )
    req = h.ReqToTokenPool(
        size=8, max_context_len=16384, device="cpu", enable_memory_saver=False
    )
    pool = h.SWAKVPool(
        size=kv_size,
        size_swa=kv_size,
        page_size=page,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=4,
        full_attention_layer_ids=[1],
        swa_attention_layer_ids=[0],
        device="cpu",
    )
    with patch.object(swa, "current_platform", TpuSRTPlatform()):
        allocator = h.SWATokenToKVPoolAllocator(
            size=kv_size,
            size_swa=kv_size,
            page_size=page,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=pool,
            need_sort=False,
        )
    assert isinstance(allocator.full_attn_allocator, TpuPagedTokenToKVPoolAllocator)
    cache = UnifiedRadixCache(
        h.CacheInitParams(
            disable=False,
            req_to_token_pool=req,
            token_to_kv_pool_allocator=allocator,
            page_size=page,
            sliding_window_size=2048,
            tree_slots=h.tree_slots_of((FULL, SWA), window=2048),
            tree_core_backend="python",
        )
    )
    return cache, allocator


class Copies(h._FakeRaidenController):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.labels = torch.full((self.host.capacity,), -1, dtype=torch.int64)
        self.widths = []

    def write(self, device_indices, *a, **kw):
        host = super().write(device_indices, *a, **kw)
        if host is not None:
            self.labels[host] = device_indices.long()
            self.widths.append(len(host))
        return host


def verify_path(ctrl, leaf, device_labels):
    n = leaf
    labels = []
    on_device = []
    while n.parent is not None:
        cd = n.component_data[FULL]
        if cd.value is not None:
            v = cd.value.long()
            on_device.append(v)
        else:
            assert cd.host_value is not None
            v = ctrl.labels[cd.host_value]
        assert len(v) == len(n.key)
        labels.append(v)
        n = n.parent
    assert torch.equal(torch.cat(labels[::-1]), device_labels.long())
    return torch.cat(on_device)


def case(reverse, host_pages, rows):
    paths = PATHS[::-1] if reverse else PATHS
    free = host_pages * PAGE
    capacity = sum(f + a + tail_size for f, a, tail_size in paths) + free
    cache, allocator = build(capacity, PAGE)
    c = _attach_write_back(
        cache,
        host_capacity=sum(tail_size for f, a, tail_size in paths) + free,
        swa_host_capacity=100000,
        copy_ahead_tokens=0,
        controller_cls=Copies,
    )
    pinned = []
    holding = []
    for i, (f, a, tail_size) in enumerate(paths):
        path = [10 + i] * f
        path.extend([20 + i] * a)
        path.extend([30 + i] * tail_size)
        d = allocator.full_attn_allocator.alloc(len(path))
        w = allocator.swa_attn_allocator.alloc(2048)
        allocator.set_full_to_swa_mapping(d[-2048:], w)
        k = RadixKey(array("q", path))
        cache.insert(
            InsertParams(
                key=k, value=d, component_evicted_seqlens={SWA: len(path) - 2048}
            )
        )
        tree = cache.tree_core
        deepest = cache.match_prefix(MatchPrefixParams(key=k)).last_device_node
        tail = _node(cache, deepest)
        assert len(tail.key) == 2048
        leaf = tail.parent
        if tail_size > 2048:
            root, _ = tree._split_node(leaf.key, leaf, f + a)
        else:
            root = leaf
        if f:
            tree._split_node(root.key, root, f)
        assert len(root.key) == a
        assert (
            cache.evict(EvictParams(num_tokens=tail_size)).num_tokens_evicted
            == tail_size
        )
        assert root in tree.evictable_device_leaves and not root.backuped
        # Hold earlier branches during setup. In reverse order the first
        # device leaf would otherwise fit in space reserved for the next
        # host descendant before we finish constructing the fixture.
        holding.append((root.id, cache.inc_lock_ref(root.id).to_dec_params()))
        descendant = deepest
        lock = cache.inc_host_lock_ref(descendant).to_dec_params()
        pinned.append(
            (descendant, lock, d.clone(), tail.component_data[SWA].host_value.clone())
        )
    for node_id, receipt in holding:
        cache.dec_lock_ref(node_id, receipt)
    reserve = allocator.full_available_size() - FREE
    if reserve:
        assert allocator.full_attn_allocator.alloc(reserve) is not None
    assert (
        allocator.swa_attn_allocator.alloc(allocator.swa_available_size() - WINDOW_FREE)
        is not None
    )
    assert allocator.swa_available_size() == WINDOW_FREE
    cached = sum(a + f for f, a, _ in paths)
    assert cache.full_evictable_size() == cached
    assert c.host.available_size() == free
    assert allocator.full_available_size() == FREE
    host_swa_free = c.swa_host.available_size()
    c.widths.clear()
    waits = len(c.waits)
    pref = torch.zeros(rows, dtype=torch.int32)
    first = torch.full((rows,), -1, dtype=torch.int32)
    seq = torch.full((rows,), NEED // rows, dtype=torch.int32)
    seq[0] += NEED - int(seq.sum())
    estimate = NEED + PAGE * rows
    bound = sum(((int(e) + PAGE - 1) // PAGE) * PAGE for e in seq)
    demand = allocator.get_extend_allocation_demand(
        pref, seq, conservative_num_tokens=estimate, shard_size=1
    )
    assert demand in (estimate, bound)
    required = (demand - FREE + PAGE - 1) // PAGE
    emulated = hasattr(cache, "_write_back_blocked_tail")
    try:
        out = alloc_paged_token_slots_extend(
            cache, pref, pref, seq, seq, first, NEED, return_host=True
        )
    except RuntimeError as e:
        if "Prefill out of memory." not in str(e):
            raise
        out = None
    ok = out is not None
    assert ok == (emulated and host_pages >= required)
    freed = free - c.host.available_size()
    assert c.widths == ([required * PAGE] if ok else [])
    assert len(c.waits) - waits == int(ok)
    assert c.swa_host.available_size() == host_swa_free
    after = allocator.full_available_size()
    resident = []
    for n, _, labels, window in pinned:
        leaf = _node(cache, n)
        assert (
            leaf.evicted
            and leaf.backuped
            and leaf.component_data[FULL].host_lock_ref > 0
        )
        assert torch.equal(leaf.component_data[SWA].host_value, window)
        resident.append(verify_path(c, leaf, labels))
    active = torch.cat(resident)
    assert len(active) == cached - freed == cache.full_evictable_size()
    if ok:
        assert len(out) == len(set(out.tolist())) == NEED
        assert min(out.tolist()) >= PAGE
        window = allocator.translate_loc_from_full_to_swa(out)
        assert int(window.min()) >= PAGE and len(set(window.tolist())) == NEED
        in_use = torch.zeros(capacity + PAGE, dtype=torch.bool)
        in_use[active] = True
        assert not in_use[out.long()].any()
        allocator.free(out)
    assert allocator.swa_available_size() == WINDOW_FREE
    assert allocator.full_available_size() == FREE + freed
    for n, l, _, _ in pinned:
        cache.dec_host_lock_ref(n, l)
    released = cache.evict(EvictParams(num_tokens=capacity)).num_tokens_evicted
    assert released + freed == cached and cache.full_evictable_size() == 0
    assert allocator.full_available_size() == FREE + cached
    return dict(
        build=sys.argv[1],
        reversed=int(reverse),
        spare_pages=host_pages,
        requests=rows,
        need=NEED,
        estimate=estimate,
        bound=bound,
        demand=demand,
        short_pages=required,
        success=int(ok),
        writeback_pages=freed // PAGE,
        free_after_extend=after,
        device_evicted=freed,
        slots_checked=sum(sum(p) for p in paths),
        unique_new_full_slots=NEED if ok else 0,
        unique_new_window_slots=NEED if ok else 0,
        drained=int(cache.full_evictable_size() == 0),
    )


def main():
    assert len(sys.argv) == 2
    torch.set_num_threads(1)
    copy_ahead_module.install(cache_cls=UnifiedRadixCache)
    logging.disable(logging.ERROR)
    writer = None
    for reverse in (False, True):
        for spare in (14, 32, 0, 7, 8, 9, 10, 11):
            for rows in range(1, 5):
                # An expected OOM prints a diagnostic tree.
                with redirect_stdout(StringIO()):
                    result = case(reverse, spare, rows)
                if writer is None:
                    writer = csv.DictWriter(
                        sys.stdout, result.keys(), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(result)
                sys.stdout.flush()


if __name__ == "__main__":
    main()
