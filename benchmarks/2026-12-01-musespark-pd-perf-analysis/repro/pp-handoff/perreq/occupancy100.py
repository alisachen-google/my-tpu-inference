"""Attribute FULL HBM page-time on a fixed-arrival CPU replay of D.

Classify once per modelled real allocation. Retire superseded IDs on
all release paths. Track newly completed tail pages separately from
working and speculative reservations. Classification is by request-local
origin, so earlier generated text in a later prompt is a prompt here.
No token content, per-client output, device clocks or live GPU/TPU required.
"""

import argparse
import json
import multiprocessing
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from dual98 import REAL, fixture, replay
from phys99 import Placement
from scan98 import POOLS

FREE, PROMPT, BOUNDARY, ACTIVE, MIXED, OUTPUT = range(6)
NAMES = (
    "free",
    "prompt",
    "boundary",
    "growth",
    "mixed",
    "output",
    "protect",
    "evict",
    "private",
    "used",
)


class Timeline(Placement):
    def __init__(self, policy="all", *, warmup=0):
        super().__init__()
        assert policy in ("all", "drop_output", "prompt")
        self.policy = policy
        self.warmup = warmup
        self.prev = None
        self.hist = []
        self.evt = Counter()
        self.areas = np.zeros(len(NAMES))
        self.elapsed = 0.0
        self.snapshot = None

    def bind(self, cache, pages, ps):
        super().bind(cache, pages, ps)
        self.cache = cache
        self.kind = np.zeros(pages + 1, dtype=np.int8)
        self.count = np.zeros(6, dtype=np.int64)
        self.count[FREE] = pages

    def begin(self, t, event, p, o):
        if self.prev is None:
            self.start = t
        else:
            assert t >= self.prev
            span = max(t - max(self.prev, self.start + self.warmup * 1e6), 0) / 1e6
            if span:
                self.hist.append((span, *self.snapshot))
                self.areas += span * self.snapshot
                self.elapsed += span
        self.prev = t
        self.prompt = p
        self.event = event

    def retained(self, final):
        p = self.prompt
        if self.policy == "drop_output":
            return min(final, (p + REAL - 1) // REAL)
        if self.policy == "prompt":
            return min(final, p // REAL)
        return final

    def move(self, ids, target, origin):
        if not len(ids):
            return
        assert np.all(self.kind[ids] == origin)
        self.kind[ids] = target
        self.count[target] += len(ids)
        self.count[origin] -= len(ids)

    def track(self, values, taken):
        ids = values[:: self.ps].numpy() // self.ps
        super().track(values, taken)
        if taken:
            if self.event == 0:
                # The final partial prompt page cannot already be held.
                k = int(bool(self.prompt % REAL))
                self.move(ids[: len(ids) - k], PROMPT, FREE)
                if k:
                    self.move(ids[-1:], BOUNDARY, FREE)
            else:
                assert self.event in (1, 2)
                self.move(ids, ACTIVE, FREE)
        elif len(ids):
            tags = self.kind[ids]
            assert (tags != FREE).all()
            self.count -= np.bincount(tags, minlength=6)
            self.count[FREE] += len(ids)
            self.kind[ids] = FREE

    def release(self, x, final):
        a = self.prompt // REAL
        assert final >= a and self.event == 3
        # This replay treats every generated tail as private. A crossing
        # page contains input and generated KV. Do not count it as output.
        rows = x["slots"][a * self.ps : final * self.ps : self.ps].numpy() // self.ps
        k = int(bool(self.prompt % REAL) and final > a)
        if k:
            self.move(rows[:1], MIXED, BOUNDARY)
        self.move(rows[k:], OUTPUT, ACTIVE)
        self.evt["committed_mixed"] += k
        self.evt["committed_output"] += len(rows) - k
        super().release(x, final)

    def assert_occupancy(self, held):
        super().assert_occupancy(held)
        n = self.count
        assert n.sum() == self.pages and self.pages - n[0] == held and (n >= 0).all()
        self.evt["events"] += 1
        if held == 0 or self.evt["events"] % 127 == 0:
            assert np.array_equal(n, np.bincount(self.kind[1:], minlength=6))
            assert np.array_equal(self.mask, self.kind != FREE)
        protected = self.cache.full_protected_size() // self.ps
        evict = self.cache.full_evictable_size() // self.ps
        private = held - protected - evict
        assert private >= n[ACTIVE] + n[BOUNDARY]
        # Every published output page is distinct from all modelled future
        # prompt pages. It must be unlocked once the request has completed.
        assert evict >= n[MIXED] + n[OUTPUT]
        self.snapshot = np.array([*n, protected, evict, private, held])

    def summary(self):
        assert self.elapsed > 0 and not self.mask.any() and self.count[0] == self.pages
        assert abs(self.elapsed - (self.prev - self.start) * 1e-6 + self.warmup) < 1e-3
        a = np.array(self.hist)
        stats = dict(
            elapsed=self.elapsed,
            cap=self.pages,
            mean=dict(zip(NAMES, (self.areas / self.elapsed).tolist())),
            events=dict(self.evt),
        )
        for name in (
            "output",
            "mixed",
            "used",
            "evict",
            "growth",
            "private",
            "protect",
        ):
            col = NAMES.index(name) + 1
            z = a[a[:, col].argsort()]
            ix = np.searchsorted(
                z[:, 0].cumsum(), self.elapsed * np.array([0.5, 0.9, 0.99])
            )
            stats[name] = z[ix, col].astype(int).tolist()
        stats["over95"] = float(a[a[:, -1] > 0.95 * self.pages, 0].sum() / self.elapsed)
        return stats


def run(job):
    path, idx, ratio, ps, policy, limit, warm = job
    g = json.loads(path.read_bytes())[idx]
    place = Timeline(policy, warmup=warm)
    stats, costs = replay(g, *POOLS[ratio], True, ps, limit, True, placement=place)
    assert not stats.get("f_blocked") and not stats.get("w_blocked")
    assert len(costs) == stats["requests"]
    return dict(
        run=path.stem,
        worker=idx,
        ratio=ratio,
        policy=policy,
        stats=stats,
        **place.summary(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--ps", type=int, default=4)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--ratios", nargs="+", type=int, choices=sorted(POOLS), default=[16])
    p.add_argument("--policies", nargs="+", default=["all", "drop_output", "prompt"])
    args = p.parse_args()
    torch.set_num_threads(1)
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=args.ps)
    )
    jobs = [
        (path, r, ratio, args.ps, policy, args.limit, args.warmup)
        for ratio in args.ratios
        for policy in args.policies
        for path in args.paths
        for r in range(2)
    ]
    with multiprocessing.get_context("fork").Pool(
        args.workers, maxtasksperchild=1
    ) as pool:
        for x in pool.imap_unordered(run, jobs):
            print(json.dumps(x, separators=(",", ":")), flush=True)
