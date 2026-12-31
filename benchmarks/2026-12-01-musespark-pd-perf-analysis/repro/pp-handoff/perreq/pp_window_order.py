"""Exercise existing SWA eviction policies on a fixed D arrival sequence.

Use only inside a short-lived, offline CPU replay process. This uses the
serving component's demotion methods on the real Python tree. D matches are
FULL-only. We omit media anchors, page copies and accelerator execution.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.environ import envs
from dual98 import SW, fixture, replay


class WindowOrder:
    def __init__(self, mode, stack):
        if mode not in ("lru", "stale", "final", "both"):
            raise ValueError("Unknown window eviction mode")
        self.stale = mode in ("stale", "both")
        self.final = mode in ("final", "both")
        self.stack = stack
        stack.enter_context(
            envs.SGLANG_OPT_SWA_EVICT_STALE_WINDOWS_FIRST.override(self.stale)
        )
        stack.enter_context(
            envs.SGLANG_OPT_SWA_DEMOTE_FINAL_WINDOWS.override(self.final)
        )

    def bind(self, cache, ps, stats):
        self.comp = cache.components[SW]
        assert self.comp._evict_stale_windows_first == self.stale
        assert self.comp.demotes_final_windows == self.final
        self.ps = ps
        self.stats = stats
        assert not self.comp.cap_enabled
        lru = cache.tree_core.lru_lists[SW]
        change = lru.reset_node_lru

        def reset(node, *, skip_host_backup=False):
            key = "stale" if skip_host_backup else "final"
            self.stats[key + "_demotions"] += 1
            return change(node, skip_host_backup=skip_host_backup)

        self.stack.enter_context(patch.object(lru, "reset_node_lru", reset))

    def insert(self, x, result, finished):
        # dual98 already handles the lock and page retirement. Deliberately
        # call only the ordering part of cleanup, with no media exemption.
        if finished:
            x["window_last"] = result.last_device_node
        if self.stale and result.last_device_node is not None:
            self.comp.tree_core.demote_stale_swa_windows(
                SW, result.last_device_node, exempt=None
            )

    def release(self, x):
        if self.final and x.get("window_last") is not None:
            req = SimpleNamespace(
                swa_stale_window_floor=x["hit"] * self.ps,
                last_node=x["window_last"],
                swa_media_end=None,
            )
            self.comp.demote_final_windows(req)


def compare(group, full, window, ps, limit, modes):
    if not modes or modes[0] != "lru" or len(modes) != len(set(modes)):
        raise ValueError("Start with LRU and run each policy once")
    if not group[1]:
        raise ValueError("Empty worker timeline")
    out = {}
    for mode in modes:
        with ExitStack() as stack:
            policy = WindowOrder(mode, stack)
            stats, costs = replay(
                group, full, window, True, ps, limit, True, window_policy=policy
            )
            out[mode] = stats
            ids, pages = zip(*costs, strict=True)
            if mode == "lru":
                base = dict(costs)
            elif set(ids) != base.keys():
                raise ValueError("Timeline mismatch")
            stats["higher"] = sum(p > base[i] for i, p in costs)
            stats["lower"] = sum(p < base[i] for i, p in costs)
            assert sum(pages) == stats["incoming"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("full", type=int)
    parser.add_argument("window", type=int)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--ps", type=int, default=4)
    parser.add_argument("--group", type=int, choices=(0, 1))
    args = parser.parse_args()
    torch.set_num_threads(1)
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=args.ps)
    )
    for i, group in enumerate(json.loads(args.data.read_bytes())):
        if args.group is None or i == args.group:
            results = compare(
                group,
                args.full,
                args.window,
                args.ps,
                args.limit,
                ("lru", "stale", "final", "both"),
            )
            print(json.dumps(dict(worker=i, stats=results)), flush=True)


if __name__ == "__main__":
    main()
