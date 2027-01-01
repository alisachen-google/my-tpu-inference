"""CPU pressure replay for large Full victims. Only synthetic page labels."""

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
    Copies,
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


def verify(ctrl, leaf, ids):
    saved = []
    parts = 0
    while leaf.parent is not None:
        cd = leaf.component_data[FULL]
        if cd.value is not None:
            v = cd.value.long()
        else:
            assert cd.host_value is not None
            v = ctrl.labels[cd.host_value]
        assert len(v) == len(leaf.key)
        saved.append(v)
        parts += 1
        leaf = leaf.parent
    assert torch.equal(torch.cat(saved[::-1]), ids.long())
    return parts


def setup(pages, copy, headroom=None):
    tail = 8 * PAGE
    n = pages * PAGE
    total = n + tail
    cache, alloc = build(total + PAGE, PAGE)
    ctrl = _attach_write_back(
        cache,
        host_capacity=(n if headroom is None else headroom * PAGE) + tail,
        swa_host_capacity=tail,
        copy_ahead_tokens=0,
        controller_cls=Copies,
    )
    ids = alloc.full_attn_allocator.alloc(total)
    window = alloc.swa_attn_allocator.alloc(tail)
    alloc.set_full_to_swa_mapping(ids[-tail:], window)
    key = RadixKey(array("q", [17]) * total)
    cache.insert(InsertParams(key=key, value=ids, component_evicted_seqlens={SWA: n}))
    leaf_id = cache.match_prefix(MatchPrefixParams(key=key)).last_device_node
    leaf = _node(cache, leaf_id)
    assert len(leaf.key) == tail and len(leaf.parent.key) == n
    assert cache.evict(EvictParams(num_tokens=tail)).num_tokens_evicted == tail
    assert leaf.evicted and leaf.backuped and not leaf.parent.backuped
    assert leaf.parent in cache.tree_core.evictable_device_leaves
    ctrl.widths.clear()
    ctrl.waits.clear()
    cache._write_back_copy_ahead = h.WriteBackCopyAhead(
        cache=cache, copy_ahead_tokens=copy * PAGE
    )
    return cache, alloc, ctrl, leaf, ids, window


def case(pages, goal, ready, copy):
    cache, alloc, ctrl, leaf, ids, window = setup(pages, copy)
    ahead = cache._write_back_copy_ahead
    before = alloc.full_available_size()
    t1 = time.perf_counter_ns()
    cache.check_hicache_events()
    prep = time.perf_counter_ns() - t1
    limit = ahead._caps[False] // PAGE
    assert 0 <= sum(ctrl.widths) <= limit * PAGE
    assert (
        alloc.full_available_size() == before
        and cache.full_evictable_size() == pages * PAGE
    )
    if ready:
        ctrl.land_all()
        cache.check_hicache_events()
    slots = sum(ctrl.widths) // PAGE
    assert slots <= limit
    waits = len(ctrl.waits)
    assert verify(ctrl, leaf, ids) >= 2
    ctrl.widths.clear()
    t2 = time.perf_counter_ns()
    freed = cache.evict(EvictParams(num_tokens=goal * PAGE)).num_tokens_evicted // PAGE
    elapsed = time.perf_counter_ns() - t2
    assert goal <= freed <= pages, (goal, freed)
    assert before + freed * PAGE == alloc.full_available_size()
    assert cache.full_evictable_size() == (pages - freed) * PAGE
    wrote = sum(ctrl.widths) // PAGE
    assert freed <= slots + wrote <= pages
    parts = verify(ctrl, leaf, ids)
    assert not ctrl.ack_write_queue
    return dict(
        build=sys.argv[1],
        pages=pages,
        goal=goal,
        ready=int(ready),
        window=copy,
        cap=limit,
        preissued=slots,
        sync=wrote,
        freed=freed,
        over=freed - goal,
        waits=len(ctrl.waits) - waits,
        parts=parts,
        checked=len(ids),
        prep_ns=prep,
        eviction_ns=elapsed,
    )


def replay(copy):
    cap = copy - copy // 4
    cases = [cap - 1, cap, cap + 1, 2 * cap, 5 * cap, 6 * cap, 8 * cap]
    for n in cases:
        for k in sorted({1, cap // 2, cap, cap + 1, 2 * cap, n}):
            if k > n:
                continue
            for ready in (True, False):
                yield case(n, k, ready, copy)


if __name__ == "__main__":
    copy_ahead_module.install(cache_cls=UnifiedRadixCache)
    logging.disable(logging.ERROR)
    torch.set_num_threads(1)
    w = None
    for r in replay(128):
        if w is None:
            w = csv.DictWriter(sys.stdout, fieldnames=list(r), lineterminator="\n")
            w.writeheader()
        w.writerow(r)
        sys.stdout.flush()
