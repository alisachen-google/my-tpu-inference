"""Force host and HBM pressure before the hot branch comes back."""

import csv
import logging
import sys

import torch

from pp_large_victim import (
    FULL,
    PAGE,
    EvictParams,
    UnifiedRadixCache,
    copy_ahead_module,
    setup,
)


class FreeList:
    def __init__(self, n):
        self.busy = torch.ones(n, dtype=torch.bool)

    def alloc(self, n):
        idx = (~self.busy).nonzero().flatten()[:n]
        if len(idx) < n:
            return None
        self.busy[idx] = True
        return idx

    def available_size(self):
        return int((~self.busy).sum().item())

    def free(self, idx):
        assert len(torch.unique(idx)) == len(idx) and self.busy[idx].all()
        self.busy[idx] = False


def case(pages, quota, pressure, pin):
    cache, a, c, leaf, ids, window = setup(pages, 128)
    receipt = cache.inc_host_lock_ref(leaf.id).to_dec_params() if pin else None
    first = cache.evict(EvictParams(num_tokens=quota * PAGE)).num_tokens_evicted // PAGE
    assert first >= quota
    assert c.widths == [pages * PAGE] and not c.host.available_size()
    c.host = FreeList((pages + 8) * PAGE)
    cache.components[FULL]._full_kv_pool_host = c.host
    c.mem_pool_host.available_size = c.host.available_size
    c.widths.clear()
    c.waits.clear()
    evicted = cache.evict_host(pressure * PAGE) // PAGE if pressure else 0
    assert c.host.available_size() == evicted * PAGE
    # An unrelated request consumes as many of the reclaimed slots as needed.
    extra = c.host.alloc(min(pressure, evicted) * PAGE)
    assert extra is not None
    c.labels[extra] = -1
    again = 0
    if first < pages:
        again = (
            cache.evict(
                EvictParams(num_tokens=(pages - first) * PAGE)
            ).num_tokens_evicted
            // PAGE
        )
    left = pages - first - again
    assert 0 <= left <= pages
    assert cache.full_evictable_size() == left * PAGE
    assert a.full_available_size() == (pages + 9 - left) * PAGE
    if pin:
        cache.dec_host_lock_ref(leaf.id, receipt)
    pool = c.host
    live = [extra]
    pending = list(cache.tree_core.root_node.children.values())
    depth = 0
    while pending:
        node = pending.pop()
        depth += len(node.key)
        h = node.component_data[FULL].host_value
        d = node.component_data[FULL].value
        expected = ids[depth - len(node.key) : depth].long()
        if d is not None:
            assert torch.equal(d.long(), expected)
        if h is not None:
            assert torch.equal(c.labels[h], expected)
            live.append(h)
        assert h is not None or d is not None
        pending.extend(node.children.values())
    live = torch.cat(live)
    assert len(torch.unique(live)) == len(live) == int(pool.busy.sum().item())
    if pin:
        assert depth == (pages + 8) * PAGE
    return dict(
        arm=sys.argv[1],
        pages=pages,
        quota=quota,
        pressure=pressure,
        pin=int(pin),
        freed=first,
        host_release=evicted,
        admitted=len(extra) // PAGE,
        second_write=sum(c.widths) // PAGE,
        second_waits=len(c.waits),
        unavailable=left,
        lost=pages + 8 - depth // PAGE,
    )


if __name__ == "__main__":
    copy_ahead_module.install(cache_cls=UnifiedRadixCache)
    torch.set_num_threads(1)
    logging.disable(logging.ERROR)
    out = None
    for n in (192, 480, 768):
        for q in (16, 96, n // 2, n - 1):
            for pressure in (0, 1, 8, 24, 96, n):
                for pin in (False, True):
                    r = case(n, q, pressure, pin)
                    if not out:
                        out = csv.DictWriter(
                            sys.stdout, fieldnames=list(r), lineterminator="\n"
                        )
                        out.writeheader()
                    out.writerow(r)
                    sys.stdout.flush()
