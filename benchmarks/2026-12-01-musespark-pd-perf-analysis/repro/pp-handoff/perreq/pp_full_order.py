"""Replay one fixed pair of decode worker timelines through FULL eviction.

Use the existing Python FULL+SWA fixture, set its normal eviction policy
at construction, and record how live candidates are actually ranked. The
original number of tokens in a page is scaled to ps. The TLRU budget scales
with it. Do not infer serving throughput or model accuracy from page counts.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

import torch

from dual98 import REAL, fixture, replay
from pp_window_order import WindowOrder


def setting(name, ps):
    if name in ("lru", "lfu", "slru", "fifo"):
        return name, None
    if name.startswith("tlru") and name[4:].isdigit():
        pages = int(name[4:])
        if pages > 0:
            return "tlru", dict(threshold=pages * ps, next_prompt_estimate=0)
    if name.startswith("slru") and name[4:].isdigit():
        threshold = int(name[4:])
        if threshold > 0:
            return "slru", dict(protected_threshold=threshold)
    raise ValueError("Unsupported FULL policy or budget")


class FullOrder(WindowOrder):
    def __init__(self, name, ps, stack):
        super().__init__("lru", stack)
        mode, cfg = setting(name, ps)
        make = fixture.CacheInitParams

        def configured(*args, **kwargs):
            if "eviction_policy" in kwargs or "eviction_policy_config" in kwargs:
                raise ValueError("Fixture already sets eviction parameters")
            return make(
                *args, **kwargs, eviction_policy=mode, eviction_policy_config=cfg
            )

        stack.enter_context(patch.object(fixture, "CacheInitParams", configured))
        self.mode = mode
        self.hits = Counter()

    def bind(self, cache, ps, stats):
        super().bind(cache, ps, stats)
        tree = cache.tree_core
        assert tree.is_write_back and tree.tlru_bookkeeping == (self.mode == "tlru")
        strategy = tree.eviction_strategy
        assert type(strategy).__name__.lower() == self.mode + "strategy"
        priority = strategy.get_priority

        def score(node):
            key = priority(node)
            self.hits[node.hit_count] += 1
            if self.mode == "tlru" and key[0] < 0:
                stats["safe_scores"] += 1
            return key

        self.stack.enter_context(patch.object(strategy, "get_priority", score))


def compare(group, full, window, ps, modes, limit=0):
    if not modes or modes[0] != "lru" or len(set(modes)) != len(modes):
        raise ValueError("Start with LRU, one run per policy")
    if not group[1] or limit < 0:
        raise ValueError("Expected nonempty worker timeline")
    results = {}
    for mode in modes:
        with ExitStack() as stack:
            obs = FullOrder(mode, ps, stack)
            stats, costs = replay(
                group, full, window, True, ps, limit, True, window_policy=obs
            )
            paired = dict(costs)
            assert (
                len(paired) == len(costs) and sum(paired.values()) == stats["incoming"]
            )
            if mode == "lru":
                base = paired
            if base.keys() != paired.keys():
                raise ValueError("Request set changed")
            stats["higher"] = sum(p > base[i] for i, p in costs)
            stats["lower"] = sum(p < base[i] for i, p in costs)
            stats["scores"] = sum(obs.hits.values())
            stats["nonzero"] = stats["scores"] - obs.hits[0]
            stats["multi"] = sum(v for i, v in obs.hits.items() if i >= 2)
            stats["max_hits"] = max(obs.hits, default=0)
            # TLRU's first comparison uses the mask, then recency.
            assert not stats.get("full_calls") or stats["scores"]
            results[mode] = stats
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("full", type=int)
    p.add_argument("window", type=int)
    p.add_argument("--ps", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--modes",
        nargs="+",
        default=["lru", "lfu", "slru", "fifo", "tlru32", "tlru128"],
    )
    p.add_argument("--group", type=int, choices=(0, 1))
    a = p.parse_args()
    if a.full % REAL or a.window % (8 * REAL) or min(a.ps, a.full, a.window) < 1:
        p.error("unaligned pool")
    torch.set_num_threads(1)
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=a.ps)
    )
    for i, g in enumerate(json.loads(a.data.read_bytes())):
        if a.group is None or i == a.group:
            stats = compare(g, a.full, a.window, a.ps, a.modes, a.limit)
            print(json.dumps(dict(worker=i, stats=stats)), flush=True)


if __name__ == "__main__":
    main()
