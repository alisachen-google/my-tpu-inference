"""Run the causal ranking after changing only the real FULL leaf priority."""

import argparse
import json
import multiprocessing
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dual98 import REAL, WIN, cp, fixture, replay
from history103 import Online
from occupancy100 import Timeline
from scan98 import POOLS


class Ranked(Timeline):
    def __init__(self, kind, bonus, window, cond):
        super().__init__()
        self.order = Online(kind, bonus, window, cond)
        self.rules = Counter()

    def bind(self, cache, pages, ps):
        super().bind(cache, pages, ps)
        self.mark = np.zeros(pages + 1, dtype=np.int64)
        full = cache.components[cp.FULL]
        start = full._evict_device_start
        key = full._device_eviction_key
        self.reclaim = 0
        evict = cache.evict

        def free(params):
            self.reclaim += 1
            try:
                return evict(params)
            finally:
                self.reclaim -= 1

        def prepare(n):
            self.order.before_walk()
            return start(n)

        def rank(node):
            self.rules["ranks"] += 1
            previous = key(node)
            page = int(node.key.token_ids[0])
            if page not in self.order.tags:
                self.rules["untagged"] += 1
                return 0, previous
            return self.order.value(SimpleNamespace(label=[page], last=previous))

        cache.evict = free
        full._evict_device_start = prepare
        full._device_eviction_key = rank

    def begin(self, t, event, p, o):
        super().begin(t, event, p, o)
        self.order.time = t
        self.output = o

    def track(self, values, taken):
        ids = values[:: self.ps].numpy() // self.ps
        if not taken:
            if self.reclaim:
                for v in self.mark[ids].tolist():
                    if v:
                        self.order.tags.pop(v, None)
            self.mark[ids] = 0
        super().track(values, taken)

    def extend(self, x, size):
        super().extend(x, size)
        if self.event == 0:
            x["clock0"] = self.prev
            lim = max(0, (self.prompt - WIN) // REAL)
            self.order.arrive(
                id(x), x["key"][: lim * self.ps : self.ps], self.prompt, x["hit"]
            )
        if self.event == 1:
            x["clock1"] = self.prev

    def release(self, x, final):
        super().release(x, final)
        seq = x["key"][: final * self.ps : self.ps]
        ids = x["slots"][: final * self.ps : self.ps].numpy() // self.ps
        self.mark[ids] = seq
        self.order.finish(
            id(x), seq, self.prompt, self.output, x["hit"], x["clock0"], x["clock1"]
        )


def run(job):
    path, d, ratio, kind, bonus, window, cond, limit = job
    g = json.loads(path.read_bytes())[d]
    order = Ranked(kind, bonus, window, cond)
    stats, costs = replay(g, *POOLS[ratio], True, 4, limit, True, placement=order)
    assert not order.order.ctx and order.rules["ranks"] > 0
    assert not stats.get("f_blocked") and not stats.get("w_blocked")
    return dict(
        run=path.stem,
        worker=d,
        ratio=ratio,
        mode=kind,
        weight=bonus,
        horizon=window,
        conditional=cond,
        rules=order.rules,
        **stats,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--ratios", type=int, nargs="+", default=[16, 64])
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--tests", nargs="+", default=["context:180:30:1", "context:180:60:1"]
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=4)
    )
    jobs = []
    for desc in a.tests:
        mode, weight, horizon, cond = desc.split(":")
        for ratio in a.ratios:
            for path in a.paths:
                for d in (0, 1):
                    jobs.append(
                        (
                            path,
                            d,
                            ratio,
                            mode,
                            int(weight),
                            int(horizon),
                            int(cond),
                            a.limit,
                        )
                    )
    with multiprocessing.get_context("fork").Pool(
        a.workers, maxtasksperchild=1
    ) as pool:
        for x in pool.imap_unordered(run, jobs):
            print(json.dumps(x, separators=(",", ":")), flush=True)
