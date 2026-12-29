"""Estimate sensitivity to long-offer eviction order on the captured stores.

Use the inputs required by storesize.py and the tree with the refresh_min_pages
option. Examples using the measured capacities in the server logs

    python3 refresh_replay29.py ex29-ppf80-1 47520 495 512
    python3 refresh_replay29.py f27-pp80-1 51200 400 512

REPLAY_DIR optionally points at trusted, locally built leaf_replay caches.
Keeps offers, writes and local hits fixed. Neither queueing nor changed
workload is simulated. Page lineage is reconstructed from client traces.
"""

import collections
import functools
import os
import sys
from pathlib import Path

import leaf_replay
import storesize as s


def simulate(run, pages, windows, threshold):
    mod = s.load_store(os.environ["TREE"])
    mod.StageLayoutStore = functools.partial(
        mod.StageLayoutStore, refresh_min_pages=threshold
    )
    stats = collections.Counter()
    offers = {}
    for stream in run.calls:
        store, matches = run.replay(mod, stream, pages, windows)
        stats.update(store.stats)
        offers.update(matches)
    return stats, offers


def usable(offer, own, prompt):
    end = min(offer[1], prompt // s.PAGE) * s.PAGE
    return end if end >= own + 2048 else own


def report(name, pages, windows, threshold):
    run = leaf_replay.load(name)
    header = Path(s.K.BASE, "stall", name + ".collect.txt").read_text().split()
    start, finish = s.sec(header[2]), s.sec(header[4])
    assert 0 <= start < finish and threshold > 0
    print(name, pages, windows, threshold)
    controls = None
    for mode in (0, threshold):
        stats, offers = simulate(run, pages, windows, mode)
        if controls is None:
            controls = offers
        assert controls.keys() == offers.keys()
        print(
            mode,
            "estimated computed",
            run.computed(offers, start, finish - start),
            "replay including warmup",
            {
                k: stats[k]
                for k in (
                    "landed_pages",
                    "reused_pages",
                    "refreshed_offers",
                    "evicted_pages",
                )
            },
        )
    counts = collections.Counter()
    for room, control in controls.items():
        q = run.rooms.get(room)
        if not q or "admit" not in q or not start <= q["admit"][0] < finish:
            continue
        counts["scored"] += 1
        # Check both total presence and resumability against real offer logs.
        if max(abs(control[i] - control[i + 2]) for i in range(2)) > 1:
            continue
        counts["agreement"] += 1
        own = run.own.get(room, 0) if q["recalled"] else q["admit"][1]
        before = usable(control, own, q["p"])
        after = usable(offers[room], own, q["p"])
        if after > before:
            counts["better"] += 1
            counts["saved"] += after - before
        if after < before:
            counts["worse"] += 1
            counts["lost"] += before - after
    print("control within one page", dict(counts))
    print("net on agreeing subset", counts["saved"] - counts["lost"])


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    report(sys.argv[1], *map(int, sys.argv[2:]))
