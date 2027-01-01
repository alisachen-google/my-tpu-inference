"""Re-read a hot path after a different request makes room for an extend."""

import csv
import logging
import sys
import time
from array import array

import torch

from pp_blocked_tail import (
    FULL,
    PAGE,
    SWA,
    EvictParams,
    InsertParams,
    MatchPrefixParams,
    RadixKey,
    UnifiedRadixCache,
    _attach_write_back,
    _node,
    build,
    copy_ahead_module,
    h,
)
from pp_extend_eviction import Tensors


class Moves(Tensors):
    def load(self, host_indices, node_id, extra_pools=None):
        a = self.alloc
        out = a.full_attn_allocator.alloc(len(host_indices))
        assert out is not None
        self.read(1, out, host_indices)
        for tr in extra_pools or ():
            assert tr.name == h.PoolName.SWA and tr.device_indices is None
            tr.device_indices = a.swa_attn_allocator.alloc(len(tr.host_indices))
            assert tr.device_indices is not None
            self.read(0, tr.device_indices, tr.host_indices)
        self.ack_load_queue.append(
            h.HiCacheAck(
                start_event=h.NOOP_EVENT,
                finish_event=h._FakeFuture(self.waits),
                node_ids=[node_id],
                num_tokens=len(out),
            )
        )
        return out

    def read(self, layer, dst, src):
        self.loads.append((layer, len(src)))
        for k in (0, 1):
            self.cache_kv[layer][k][dst.long()] = self.cpu[layer][k][src.long()]


def case(pages, quota, copy=128):
    tail = 8 * PAGE
    n = pages * PAGE
    total = n + tail
    cache, a = build(total + PAGE, PAGE)
    c = _attach_write_back(
        cache,
        host_capacity=total * 2,
        swa_host_capacity=tail * 3,
        copy_ahead_tokens=0,
        controller_cls=Moves,
    )
    c.alloc = a
    c.loads = []
    cache.load_back_threshold = 1
    ids = a.full_attn_allocator.alloc(total)
    w = a.swa_attn_allocator.alloc(tail)
    a.set_full_to_swa_mapping(ids[-tail:], w)
    kv = a.get_kvcache()
    c.cache_kv = [(kv.get_key_buffer(i), kv.get_value_buffer(i)) for i in (0, 1)]
    c.cpu = [
        [torch.zeros((2 * total,) + t.shape[1:], dtype=t.dtype) for t in pair]
        for pair in c.cache_kv
    ]
    expected = []
    for i, key in enumerate([w, ids]):
        expected.append([])
        for j, t in enumerate(c.cache_kv[i]):
            indices = torch.arange(len(key))
            v = (
                torch.stack(
                    (
                        indices % 256,
                        indices // 256 % 256,
                        indices // 65536,
                        indices % 251 + 2 * i + j,
                    ),
                    dim=-1,
                )
                .reshape(len(key), 1, 4)
                .to(t.dtype)
            )
            t[key.long()] = v
            expected[i].append(v.clone())
    key = RadixKey(array("q", [19]) * total)
    cache.insert(InsertParams(key=key, value=ids, component_evicted_seqlens={SWA: n}))

    def lookup():
        return cache.match_prefix(MatchPrefixParams(key=key))

    leaf_id = lookup().last_device_node
    leaf = _node(cache, leaf_id)
    assert len(leaf.key) == tail and len(leaf.parent.key) == n
    returned = cache.evict(EvictParams(num_tokens=tail))
    assert returned.num_tokens_evicted == tail and leaf.evicted
    assert leaf.parent in cache.tree_core.evictable_device_leaves
    if copy:
        cache._write_back_copy_ahead = h.WriteBackCopyAhead(
            cache=cache, copy_ahead_tokens=copy * PAGE
        )
        cache.check_hicache_events()
        c.land_all()
        cache.check_hicache_events()
    baseline = len(c.copies)
    waits = len(c.waits)
    before = a.full_available_size()
    t0 = time.perf_counter_ns()
    freed = cache.evict(EvictParams(num_tokens=quota * PAGE)).num_tokens_evicted
    evict_ns = time.perf_counter_ns() - t0
    assert before + freed == a.full_available_size()
    assert freed >= quota * PAGE
    evict_waits = len(c.waits) - waits
    # Poison every free destination before load. A falsely reported HBM hit is visible.
    for i, pool in enumerate((a.swa_attn_allocator, a.full_attn_allocator)):
        free = pool.available_size()
        tmp = pool.alloc(free)
        for t in c.cache_kv[i]:
            t[tmp.long()] = 210
        pool.free(tmp)
    hit = lookup()
    assert hit.last_host_node == leaf_id, hit.last_host_node
    assert hit.host_hit_length >= tail, hit.host_hit_length
    missing = cache.full_load_back_tokens(leaf_id)
    assert missing == freed + tail, (missing, freed)
    t1 = time.perf_counter_ns()
    assert cache.load_back(leaf_id)
    cache.loading_check(finish_count=1)
    load_ns = time.perf_counter_ns() - t1
    assert not cache.ongoing_load_back
    assert cache.full_load_back_tokens(leaf_id) == 0
    resident = []
    v = leaf
    while v.parent is not None:
        resident.append(v.component_data[FULL].value.long())
        v = v.parent
    new = torch.cat(resident[::-1])
    assert len(new) == total and len(torch.unique(new)) == total
    new_w = a.translate_loc_from_full_to_swa(new[-tail:])
    assert new_w.min() >= PAGE and len(torch.unique(new_w)) == tail
    for i, ix in enumerate([new_w, new]):
        for j, d in enumerate(c.cache_kv[i]):
            assert torch.equal(d[ix.long()], expected[i][j]), (pages, quota, i, j)
    assert cache.full_evictable_size() == total
    assert lookup().last_device_node == leaf_id
    assert c.loads == [(1, missing), (0, tail)]
    # All host backups are still present when dropping the entire path.
    writes = len(c.copies)
    assert cache.evict(EvictParams(num_tokens=total)).num_tokens_evicted == total
    assert len(c.copies) == writes
    assert cache.full_evictable_size() == 0
    return dict(
        tree=sys.argv[1],
        pages=pages,
        quota=quota,
        copy=copy,
        freed=freed // PAGE,
        wrote=sum(t for i, t in c.copies[baseline:] if i == 1) // PAGE,
        waits=evict_waits,
        full_load=missing // PAGE,
        window_load=tail // PAGE,
        slots=total + tail,
        evict_ns=evict_ns,
        load_ns=load_ns,
    )


if __name__ == "__main__":
    copy_ahead_module.install(cache_cls=UnifiedRadixCache)
    torch.set_num_threads(1)
    logging.disable(logging.ERROR)
    out = None
    for n in (97, 192, 480, 576, 768):
        for q in sorted({1, 24, 96, 97, n // 2, n - 1, n}):
            for copy in (128, 0):
                r = case(n, q, copy)
                if out is None:
                    out = csv.DictWriter(
                        sys.stdout, fieldnames=list(r), lineterminator="\n"
                    )
                    out.writeheader()
                out.writerow(r)
                sys.stdout.flush()
