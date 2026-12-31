"""Offline leaf ordering controls for the same D CPU trace.

Changing just the FULL order preserves radix splits, locks, SWA eviction,
physical allocator and all requests. These synthetic controls know future
arrival times and must never run in a service.
"""

import argparse
import json
import multiprocessing
from bisect import bisect_right
from collections import defaultdict
from itertools import accumulate
from pathlib import Path

import torch

from dual98 import REAL, WIN, cp, fixture, replay
from phys99 import Placement
from scan98 import POOLS


class Order(Placement):
    def __init__(self, group, mode):
        super().__init__()
        self.mode = mode
        sizes, rows = group
        bases = list(accumulate(sizes, initial=1))
        nexts = defaultdict(list)
        for s, f, e, p, o, actual, path in rows:
            limit = max(0, (p - WIN) // REAL)
            page = 0
            for v in path:
                if page >= limit:
                    break
                nexts[bases[v]].append(s)
                page += sizes[v]
            assert page == limit
        self.bases = bases
        self.nexts = {k: sorted(t) for k, t in nexts.items()}
        self.examined = 0
        self.now = None

    def begin(self, t, event, p, o):
        self.now = t

    def bind(self, cache, pages, ps):
        super().bind(cache, pages, ps)
        full = cache.components[cp.FULL]
        default = full._device_eviction_key

        def key(node):
            self.examined += 1
            regular = default(node)
            if self.mode == "control":
                return regular
            page = int(node.key.token_ids[0])
            first = self.bases[bisect_right(self.bases, page) - 1]
            hits = self.nexts.get(first)
            i = bisect_right(hits, self.now) if hits else 0
            delay = hits[i] - self.now if hits and i < len(hits) else float("inf")
            if self.mode == "next":
                return -delay, regular
            if self.mode == "dead":
                return delay != float("inf"), regular
            if self.mode.startswith("look"):
                return delay <= 1e6 * int(self.mode[4:]), regular
            raise ValueError(self.mode)

        full._device_eviction_key = key


def run(job):
    path, d, ratio, mode, limit = job
    g = json.loads(path.read_bytes())[d]
    if limit:
        g[1] = g[1][:limit]
    order = Order(g, mode)
    stats, _ = replay(g, *POOLS[ratio], True, 4, 0, True, placement=order)
    assert (
        not stats.get("f_blocked") and not stats.get("w_blocked") and order.examined > 0
    )
    return dict(
        run=path.stem,
        worker=d,
        ratio=ratio,
        mode=mode,
        examined=order.examined,
        **stats,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument(
        "--modes",
        nargs="+",
        default=["control", "look10", "look30", "look60", "dead", "next"],
    )
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--ratios", nargs="+", type=int, choices=sorted(POOLS), default=[16])
    args = p.parse_args()
    torch.set_num_threads(1)
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=4)
    )
    jobs = [
        (path, r, ratio, mode, args.limit)
        for ratio in args.ratios
        for mode in args.modes
        for path in args.paths
        for r in range(2)
    ]
    with multiprocessing.get_context("fork").Pool(
        args.workers, maxtasksperchild=1
    ) as pool:
        for item in pool.imap_unordered(run, jobs):
            print(json.dumps(item, separators=(",", ":")), flush=True)
