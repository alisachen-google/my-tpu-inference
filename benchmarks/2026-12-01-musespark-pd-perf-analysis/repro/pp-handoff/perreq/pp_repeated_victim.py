"""Sequential, unreturned Full allocations against one cold victim."""

import csv
import logging
import sys
import time

import torch

from pp_large_victim import (
    FULL,
    PAGE,
    SWA,
    EvictParams,
    UnifiedRadixCache,
    copy_ahead_module,
    setup,
    verify,
)


def walk(pages, unit, turns, ready, copy=128):
    cache, alloc, c, leaf, ids, window = setup(pages, copy)
    full = alloc.full_attn_allocator
    extra = full.alloc(alloc.full_available_size())
    assert len(extra) and full.available_size() == 0
    initial = leaf.component_data[SWA].host_value.clone()
    spans = []
    ahead = slow = evictions = waits = 0
    elapsed = 0
    for i in range(turns):
        nm = min(unit, pages - i * unit)
        if nm <= 0:
            break
        c.widths.clear()
        cache.check_hicache_events()
        advance = sum(c.widths) // PAGE
        assert advance <= cache._write_back_copy_ahead._caps[False] // PAGE
        if ready:
            c.land_all()
            cache.check_hicache_events()
        ahead += sum(c.widths) // PAGE
        c.widths.clear()
        a = full.available_size() // PAGE
        before = len(c.waits)
        if a < nm:
            evictions += 1
            t = time.perf_counter_ns()
            freed = (
                cache.evict(EvictParams(num_tokens=(nm - a) * PAGE)).num_tokens_evicted
                // PAGE
            )
            elapsed += time.perf_counter_ns() - t
            assert a + freed >= nm
            waits += len(c.waits) - before
        slow += sum(c.widths) // PAGE
        new = full.alloc(nm * PAGE)
        assert new is not None and len(new) == nm * PAGE
        spans.append(new)
        assert (
            full.available_size() + cache.full_evictable_size()
            == (pages - sum(len(s) // PAGE for s in spans)) * PAGE
        )
        assert torch.equal(leaf.component_data[SWA].host_value, initial)
    parts = verify(c, leaf, ids)
    used = torch.cat(spans)
    assert len(used) == len(set(used.tolist()))
    occupied = set(used.tolist())
    node = leaf
    while node.parent is not None:
        v = node.component_data[FULL].value
        if v is not None:
            assert occupied.isdisjoint(v.tolist())
        node = node.parent
    return dict(
        arm=sys.argv[1],
        total=pages,
        unit=unit,
        turns=turns,
        consumed=len(used) // PAGE,
        ready=int(ready),
        eviction_calls=evictions,
        waits=waits,
        async_pages=ahead,
        sync_pages=slow,
        total_pages=ahead + slow,
        excess_pages=ahead + slow - len(used) // PAGE,
        remaining=cache.full_evictable_size() // PAGE,
        pieces=parts - 1,
        host_ns=elapsed,
    )


def main():
    copy_ahead_module.install(cache_cls=UnifiedRadixCache)
    logging.disable(logging.ERROR)
    torch.set_num_threads(1)
    w = None
    for n in (192, 576, 768):
        for q in (16, 64, 97, 288):
            for k in sorted({1, (n + q * 2 - 1) // (2 * q), (n + q - 1) // q}):
                for ready in (True, False):
                    r = walk(n, q, k, ready)
                    if w is None:
                        w = csv.DictWriter(
                            sys.stdout, fieldnames=list(r), lineterminator="\n"
                        )
                        w.writeheader()
                    w.writerow(r)
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
