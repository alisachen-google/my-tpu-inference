"""Separate LPF waiting-prefix touches from actual LRU/FIFO eviction.
Replay only aggregate logical pages. No request IDs or prompt contents saved.
"""

import argparse
import csv
import sys
from array import array
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from pp_device_split import pools
from pp_logical_paths import PAGE, WIDTH, paths
from sglang.srt.managers import schedule_policy as sched

from pp_dual_replay import h, run
from pp_touch_index import arrange, trace, verify


class Req:
    output_ids = array("q")
    cache_salt = None
    extra_key = None

    def __init__(self, ids):
        self.ids = ids

    @property
    def origin_input_ids(self):
        return array("q", (n for n in self.ids for _ in range(WIDTH)))


class Refresh:
    def __init__(self, sets, keep, policy, phase, enabled):
        self.sets = sets
        self.keys = [Req(ids) for ids, _, _ in keep]
        for j, req in enumerate(self.keys):
            req.arrival_seq = j
        self.phase = phase
        self.enabled = enabled
        self.policy = policy
        self.waiting = self.bootstrap = self.events = self.walks = 0
        self.touches = 0
        self.runner = NS(_waiting_prefix_refresh_calls=phase, _bootstrap_arrivals=set())

    def __call__(self, seq, cache):
        for w, b in self.sets.get(seq, ()):
            self.runner.tree_cache = cache
            before = self.runner._waiting_prefix_refresh_calls
            apply = self.enabled and self.policy == "lru"
            if self.events == 0:
                assert not cache.supports_fast_match_prefix()
                assert cache.supports_prefix_sharing()
            sched.SchedulePolicy._touch_waiting_prefixes(
                self.runner,
                sched.CacheAgnosticPolicy.LPF,
                [self.keys[j] for j in w],
                [self.keys[j] for j in b],
            )
            assert self.runner._waiting_prefix_refresh_calls == before + int(apply)
            self.events += 1
            if apply and before % sched.WAITING_PREFIX_REFRESH_INTERVAL == 0:
                self.walks += 1
                self.waiting += min(len(w), sched.WAITING_QUEUE_PREFIX_MATCH_MAX)
                self.bootstrap += min(
                    len(b), sched.envs.SGLANG_WAITING_PREFIX_REFRESH_BOOTSTRAP_MAX.get()
                )

    def simulate(self, data, capacities, mode):
        original = sched.touch_waiting_prefix

        def observe(req, cache):
            self.touches += 1
            original(req, cache)

        with (
            patch.object(sched, "touch_waiting_prefix", new=observe),
            patch.object(
                sched, "get_memory", new=lambda: NS(radix_eviction_policy=self.policy)
            ),
            patch.object(
                sched, "get_disagg", new=lambda: NS(disaggregation_mode="prefill")
            ),
            sched.envs.SGLANG_ENABLE_WAITING_PREFIX_REFRESH.override(self.enabled),
        ):
            row = run(data, *capacities, 128, mode, self.policy, before_access=self)
        assert self.events > 0
        return dict(
            extra=self.touches - self.waiting - self.bootstrap,
            events=self.events,
            refreshes=self.walks,
            waiting=self.waiting,
            bootstrap=self.bootstrap,
            **row,
        )


def sweep(a):
    torch.set_num_threads(1)
    h.copy_ahead_module.install(cache_cls=h.UnifiedRadixCache)
    assert sched.WAITING_PREFIX_REFRESH_INTERVAL == 32
    assert sched.envs.SGLANG_WAITING_PREFIX_REFRESH_BOOTSTRAP_MAX.get() == 512
    name = a.source.stem
    y, t, s = trace(a.stages, a.mass, a.clients, name)
    verify(a.source, y)
    raw = list(paths(a.source, "arrival"))
    for ratio in a.ratios:
        d, w = pools(a.device, 419840, ratio)
        sizes = tuple(k // PAGE * WIDTH for k in (d, w, 10937600, 1562624))
        for mode in a.modes:
            for policy, queue, phase in (v.split(",") for v in a.arms):
                enabled = queue != "off"
                ready = "ready" if not enabled else queue
                data, keep, sets = arrange(raw, y, t, s, ready, a.handicap)
                for cadence in a.cadences:
                    assert cadence > 0
                    with patch.object(
                        sched, "WAITING_PREFIX_REFRESH_INTERVAL", cadence
                    ):
                        r = Refresh(sets, keep, policy, int(phase), enabled)
                        result = r.simulate(data, sizes, mode)
                        yield dict(
                            name=name,
                            cadence=cadence,
                            handicap=a.handicap,
                            policy=policy,
                            queue=queue,
                            phase=phase,
                            ratio=ratio,
                            **result,
                        )


def main():
    ap = argparse.ArgumentParser()
    for name in ("source", "stages", "mass", "clients"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--ratios", nargs="+", type=int, default=[16, 48])
    ap.add_argument("--handicap", type=int, default=4096)
    ap.add_argument("--cadences", nargs="+", type=int, default=[32])
    ap.add_argument("--device", type=int, required=True)
    ap.add_argument("--modes", nargs="+", default=["native"])
    ap.add_argument(
        "--arms",
        nargs="+",
        default=[
            "lru,off,0",
            "lru,ready,0",
            "lru,offer,0",
            "lru,route,0",
            "lru,route,16",
            "fifo,route,0",
        ],
    )
    a = ap.parse_args()
    w = None
    for row in sweep(a):
        if w is None:
            w = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
            w.writeheader()
        w.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
