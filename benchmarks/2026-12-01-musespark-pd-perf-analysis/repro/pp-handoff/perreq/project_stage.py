"""Replay recorded stage-store calls under alternative storage costs.

Like storesize.py, run with BASE, TRACES and TREE. The first two arguments
are the run and UTC start. Assumes a Muse PP8 host with 75 GiB per rank,
one MiB of full KV per stage-page, and a 28 MiB aggregate SWA page.
No transport contention, failed reservations, compression cost or spill
is modeled. Estimates on fixed calls cannot predict closed-loop speed.
"""

import collections
import math
import os
import sys

import storesize as store


def main(run, start):
    replay = store.Run(run)
    mod = store.load_store(os.environ["TREE"])
    t0 = store.sec(start)
    live = sum(
        q["p"] - q["admit"][1]
        for q in replay.rooms.values()
        if "admit" in q and 0 <= q["admit"][0] - t0 < 3600
    )
    print("Observed computed tokens", live)
    for ratio, slots, divisor in [
        (1, 0, 16),
        (1, 0, 12),
        (0.9, 4096, 12),
        (0.9, 2048, 12),
        (0.87, 4096, 12),
        (0.85, 4096, 12),
        (0.85, 2048, 12),
        (1, 0, 10),
        (0.9, 4096, 10),
        (0.85, 4096, 10),
    ]:
        if divisor == 16:
            # Exact baseline of f27-pp96-1, 72 GiB on the most expensive rank.
            pages, windows = 51200, 400
        else:
            pages, windows = mod.size_store(
                budget_bytes=600 * 2**30 - slots * 8 * 2**20,
                page_bytes=8 * math.ceil(ratio * 2**20),
                window_page_bytes=28 * 2**20,
                window_pages=8,
                pages_per_window_page=divisor,
            )
        offers, counts = {}, collections.Counter()
        for calls in replay.calls:
            _, out = replay.replay(mod, calls, pages, windows)
            offers.update(out)
            for s, r, ls, lr in out.values():
                counts["n"] += 1
                counts["stored"] += abs(s - ls) <= 1
                counts["resumable"] += abs(r - lr) <= 1
        total = replay.computed(offers, t0, 3600)
        print(ratio, slots, divisor, pages, windows, total, dict(counts), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
