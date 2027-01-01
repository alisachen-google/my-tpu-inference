"""Replay only the demand calculation plus the room check with ample KV."""

import csv
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from sglang.srt.mem_cache.allocation import _room_in
from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator as Base

from pp_blocked_tail import PAGE, build


def measured(cache, alloc, source):
    r = np.load(source)
    idx, pref, work = r["rows"].astype(np.int64).T
    starts = np.flatnonzero(np.r_[True, np.diff(idx) != 0])
    assert np.all(np.diff(idx) >= 0)
    calls = []
    for start, end in zip(starts, np.r_[starts[1:], len(idx)], strict=True):
        p = torch.from_numpy(pref[start:end].astype(np.int32))
        w = work[start:end]
        seq = torch.from_numpy((pref[start:end] + w).astype(np.int32))
        calls.append(
            (
                p,
                seq,
                int(w.sum() + len(w) * PAGE),
                int(((w + PAGE - 1) // PAGE).sum() * PAGE),
            )
        )
    make_room = _room_in(cache)
    assert max(x[2] for x in calls) < alloc.available_size()
    methods = (
        Base.get_extend_allocation_demand,
        type(alloc).get_extend_allocation_demand,
    )
    for i in range(-1, 8):
        for v in (0, 1) if i % 2 else (1, 0):
            m = methods[v]
            t = perf_counter_ns()
            for p, s, old, bound in calls:
                demand = m(alloc, p, s, conservative_num_tokens=old, shard_size=1)
                assert demand == (bound if v else old)
                make_room(demand)
            elapsed = perf_counter_ns() - t
            if i >= 0:
                yield dict(
                    run=source.name.split(".")[0],
                    pair=i,
                    patched=v,
                    calls=len(calls),
                    total_ns=elapsed,
                    ns_each=round(elapsed / len(calls), 2),
                )


if __name__ == "__main__":
    torch.set_num_threads(1)
    cache, alloc = build(256 * 512, PAGE)
    assert cache.supports_prefix_sharing()

    def never(*a, **kw):
        raise AssertionError("ample headroom")

    cache.evict_for_alloc = never
    w = None
    for path in sys.argv[1:]:
        for row in measured(cache, alloc, Path(path)):
            if w is None:
                w = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                w.writeheader()
            w.writerow(row)
