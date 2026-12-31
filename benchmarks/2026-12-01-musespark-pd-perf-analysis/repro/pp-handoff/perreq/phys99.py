"""Estimate physical read opportunities on real CPU allocator page ids.

All positions come from the fixed-arrival replay in dual98. Allocator
choices are real code. Device write fences, simultaneous transfers and
batching of small page growth are absent. No physical page ids are saved.
"""

import argparse
import json
import multiprocessing
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator

from dual98 import cp, fixture, replay
from scan98 import POOLS


class Placement:
    def __init__(self, contig=True):
        self.contig = contig
        self.stat = Counter()
        self.rows = []

    def begin(self, t, event, p, o):
        """Hook for observers that integrate page lifetimes between events."""

    def retained(self, final):
        """Number of full pages to publish when the request completes."""
        return final

    def bind(self, cache, pages, ps):
        self.mask = np.zeros(pages + 1, dtype=bool)
        self.ps = ps
        self.pages = pages
        self.alloc = TpuPagedTokenToKVPoolAllocator(
            size=pages * ps,
            page_size=ps,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=True,
        )
        assert self.alloc._contiguous_alloc
        self.alloc._contiguous_alloc = self.contig
        storage = cache.kv_storage()
        storage.free_token_rows.side_effect = self.ifree
        storage.free_owner_rows.side_effect = self.ifree
        storage.release_rehomed_owner_rows.side_effect = self.ifree
        storage.rehome_window.side_effect = lambda sub, kept, incoming: incoming.clone()
        # Tree eviction drains slots here. Duplicate-insert and rehome
        # actions free the previous owner via the storage hooks above.
        old = cache._drain_device_frees

        def free(values):
            for part in values.get(cp.FULL, ()):
                self.track(part, False)
                self.alloc.free_segment(part, start_pos=0)
            old(values)

        cache._drain_device_frees = free

    def ifree(self, values):
        if len(values):
            self.track(values, False)
            self.alloc.free(values)

    def track(self, values, taken):
        assert len(values) % self.ps == 0
        ids = values[:: self.ps].numpy() // self.ps
        assert (ids > 0).all() and (self.mask[ids] != taken).all()
        if len(ids) > 1:
            assert len(np.unique(ids)) == len(ids)
        self.mask[ids] = taken

    def adopt(self, x, kept, prev):
        # The insert already freed superseded physical IDs.
        assert len(kept) >= prev * self.ps
        old = x["slots"][: len(kept)]
        diff = old != kept
        if bool(torch.any(diff)):
            self.stat["rebind"] += 1
            old.copy_(kept)

    def extend(self, x, size):
        start = x.get("bound", x["hit"])
        ps = self.ps
        assert size >= start
        if start == size:
            return
        indices = self.alloc.alloc((size - start) * ps, return_host=True)
        assert indices is not None
        self.track(indices, True)
        x["slots"][start * ps : size * ps] = indices
        x["bound"] = size

    def release(self, x, final):
        self.ifree(x["slots"][final * self.ps : x.get("bound", 0) * self.ps])

    def assert_occupancy(self, held):
        n = self.pages - self.alloc.available_size() // self.ps
        assert n == held and (n or not self.mask.any()), (n, held, len(self.rows))

    def visit(self, i, x, p, o):
        ps = self.ps
        physical = x["slots"][: p // 256 * ps : ps].numpy() // ps
        assert len(physical) == p // 256
        assert (
            self.mask[physical].all()
            and (physical > 0).all()
            and len(np.unique(physical)) == len(physical)
        )
        # The hot 12-chunk loop starts refilling after the 32-chunk prologue.
        n = p // 1024
        eligible = physical[128 : 128 + max(0, (n - 32) // 12) * 48]
        pro = physical[: min(n, 32) * 4]

        def kinds(pages):
            if not len(pages):
                return [0] * 4
            blocks = pages.reshape(-1, 4)
            contig = np.diff(blocks, axis=1) == 1
            return [
                len(blocks),
                int(contig.all(1).sum()),
                int(contig[:, [0, 2]].sum()),
                int(contig.all(1).all()),
            ]

        self.rows.append(
            [
                i,
                o,
                p,
                x["hit"],
                *kinds(eligible),
                *kinds(pro),
                *kinds(physical[: n * 4]),
            ]
        )


def run(job):
    path, idx, ratio, ps, contig = job
    g = json.loads(path.read_bytes())[idx]
    place = Placement(contig)
    stats, _ = replay(g, *POOLS[ratio], True, ps, 0, True, placement=place)
    assert not stats.get("f_blocked") and not stats.get("w_blocked")
    assert sorted(row[0] for row in place.rows) == list(range(len(g[1])))
    return dict(
        run=path.stem,
        worker=idx,
        ratio=ratio,
        contig=contig,
        stats=stats,
        alloc=place.stat,
        rows=sorted(place.rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--ps", type=int, default=4)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument(
        "--ratios", nargs="+", type=int, choices=sorted(POOLS), default=[16, 64]
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=args.ps)
    )
    jobs = [
        (path, r, ratio, args.ps, contig)
        for ratio in args.ratios
        for contig in [True, False]
        if ratio == 16 or contig
        for path in args.paths
        for r in range(2)
    ]
    with multiprocessing.get_context("fork").Pool(
        args.workers, maxtasksperchild=1
    ) as pool:
        for x in pool.imap_unordered(run, jobs):
            print(json.dumps(x, separators=(",", ":")), flush=True)
