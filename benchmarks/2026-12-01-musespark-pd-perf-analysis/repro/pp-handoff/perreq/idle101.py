"""Measure what happens to each unlocked physical FULL input page in the replay.

Each idle interval ends at a new D hold, a checkpoint of already-transferred
data, physical replacement, pressure eviction, or end of observation. Uses
only identities reconstructed from the prefix tree. An output later present
in a prompt remains a separate identity in these inputs.
"""

import argparse
import json
import multiprocessing
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from dual98 import REAL, WIN, fixture, replay
from occupancy100 import PROMPT, Timeline
from scan98 import POOLS


class Idle(Timeline):
    def __init__(self, sizes, nreq):
        super().__init__()
        self.nreq = nreq
        n = sum(sizes) + 1
        self.seen = np.zeros(n, dtype=bool)
        self.present = np.zeros(n, dtype=np.int32)
        self.lost = np.zeros(n, dtype=np.float64)
        self.why = np.zeros(n, dtype=np.int8)
        self.tot = Counter()
        self.mode = "rebind"
        self.done = 0
        self.final = False
        self.held = 0

    def bind(self, cache, pages, ps):
        super().bind(cache, pages, ps)
        self.owners = np.zeros(pages + 1, dtype=np.int32)
        self.since = np.full(pages + 1, np.nan)
        self.label = np.zeros(pages + 1, dtype=np.int64)
        evict = cache.evict

        def reclaim(params):
            old = self.mode
            self.mode = "end" if self.final else "full" if params.num_tokens else "swa"
            try:
                return evict(params)
            finally:
                self.mode = old

        cache.evict = reclaim

    def close(self, ids, event):
        if not len(ids):
            return
        assert not self.owners[ids].any()
        span = (self.prev - self.since[ids]) * 1e-6
        assert np.isfinite(span).all() and (span >= 0).all()
        self.since[ids] = np.nan
        self.tot["idle_" + event] += len(ids)
        self.tot["seconds_" + event] += float(span.sum())
        if event == "hold":
            for bound in (1, 5, 10, 30, 60, 120):
                self.tot["hold_within_" + str(bound)] += int((span <= bound).sum())

    def track(self, values, taken):
        if not taken:
            ids = values[:: self.ps].numpy() // self.ps
            used = ids[self.label[ids] != 0]
            if len(used):
                assert (self.kind[used] == PROMPT).all()
                logical = self.label[used]
                assert np.array_equal(self.present[logical], used)
                self.close(used, self.mode)
                self.present[logical] = 0
                self.label[used] = 0
                self.lost[logical] = self.prev
                self.why[logical] = {"end": 4, "full": 1, "swa": 2, "rebind": 3}[
                    self.mode
                ]
        super().track(values, taken)

    def register(self, ids, logical, hold):
        if not len(ids):
            return
        assert (self.kind[ids] == PROMPT).all()
        assert (logical > 0).all() and len(logical) == len(ids)
        current = self.label[ids]
        old = current != 0
        assert np.array_equal(current[old], logical[old])
        if hold:
            assert old.all()
            self.tot["hit_protected"] += int((self.owners[ids] > 0).sum())
            self.tot["hit_total"] += len(ids)
        self.close(ids[old & (self.owners[ids] == 0)], "hold" if hold else "checkpoint")
        if not old.all():
            fresh = logical[~old]
            assert not self.present[fresh].any()
            self.present[fresh] = ids[~old]
            self.label[ids[~old]] = fresh
        self.held += int((self.owners[ids] == 0).sum())
        self.owners[ids] += 1

    def extend(self, x, size):
        super().extend(x, size)
        if self.event not in (0, 1):
            return
        p = self.prompt
        a = p // REAL
        h = x["hit"]
        indices = x["slots"][: a * self.ps : self.ps].numpy() // self.ps
        seq = np.frombuffer(x["key"], dtype=np.int64)[:: self.ps][:a]
        if self.event == 0:
            self.register(indices[:h], seq[:h], True)
            x["start_ids"] = indices[:h].copy()
            lim = max(0, (p - WIN) // REAL)
            self.tot["forced"] += (p + REAL - 1) // REAL - lim
            self.tot["requests"] += 1
            misses = seq[h:lim]
            assert not self.present[misses].any()
            cold = ~self.seen[misses]
            self.tot["first"] += int(cold.sum())
            seen = misses[~cold]
            if len(seen):
                at = self.why[seen]
                self.tot["pending"] += int((at == 0).sum())
                for reason, name in ((1, "full"), (2, "swa"), (3, "replace")):
                    self.tot["miss_" + name] += int((at == reason).sum())
                ok = seen[(at == 1) | (at == 2)]
                span = (self.prev - self.lost[ok]) * 1e-6
                assert (span >= 0).all()
                for bound in (1, 5, 10, 30, 60, 120):
                    self.tot["lost_within_" + str(bound)] += int((span <= bound).sum())
            self.seen[seq] = True
        else:
            assert np.array_equal(x.pop("start_ids"), indices[:h])
            self.register(indices[h:], seq[h:], False)
            x["all_ids"] = indices.copy()

    def release(self, x, final):
        super().release(x, final)
        ids = x.pop("all_ids")
        assert np.array_equal(
            ids, x["slots"][: len(ids) * self.ps : self.ps].numpy() // self.ps
        )
        assert (self.owners[ids] > 0).all()
        self.owners[ids] -= 1
        free = ids[self.owners[ids] == 0]
        assert np.isnan(self.since[free]).all()
        self.since[free] = self.prev
        self.held -= len(free)
        self.done += 1

    def assert_occupancy(self, held):
        super().assert_occupancy(held)
        assert self.held == self.snapshot[6], (self.held, self.snapshot[6], self.event)
        if self.done == self.nreq:
            self.final = True

    def summary(self):
        base = super().summary()
        assert (
            not self.label.any()
            and not self.present.any()
            and np.isnan(self.since).all()
        )
        assert (
            self.tot["hit_total"] == self.tot["hit_protected"] + self.tot["idle_hold"]
        )
        got = sum(v for k, v in self.tot.items() if k.startswith("seconds_"))
        m = base["mean"]
        expected = (m["evict"] - m["mixed"] - m["output"]) * base["elapsed"]
        assert abs(got - expected) < 1e-3, (got, expected)
        return dict(t=self.tot, elapsed=base["elapsed"], idle_seconds=got)


def run(job):
    path, idx, ratio, ps, limit = job
    g = json.loads(path.read_bytes())[idx]
    n = min(len(g[1]), limit) if limit else len(g[1])
    place = Idle(g[0], n)
    stats, costs = replay(g, *POOLS[ratio], True, ps, limit, True, placement=place)
    assert not stats.get("f_blocked") and not stats.get("w_blocked")
    assert len(costs) == stats["requests"] == place.tot["requests"]
    assert (
        sum(
            place.tot[k]
            for k in (
                "first",
                "pending",
                "forced",
                "miss_full",
                "miss_swa",
                "miss_replace",
            )
        )
        == stats["incoming"]
    )
    return dict(run=path.stem, worker=idx, ratio=ratio, stats=stats, **place.summary())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--ps", type=int, default=4)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--ratios", nargs="+", type=int, choices=sorted(POOLS), default=[16])
    args = p.parse_args()
    torch.set_num_threads(1)
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=args.ps)
    )
    jobs = [
        (path, r, ratio, args.ps, args.limit)
        for ratio in args.ratios
        for path in args.paths
        for r in range(2)
    ]
    with multiprocessing.get_context("fork").Pool(
        args.workers, maxtasksperchild=1
    ) as pool:
        for x in pool.imap_unordered(run, jobs):
            print(json.dumps(x, separators=(",", ":")), flush=True)
