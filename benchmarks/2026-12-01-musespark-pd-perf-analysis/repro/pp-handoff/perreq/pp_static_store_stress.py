"""Preflight a static stage store stress test. Never estimate serving time here.

Replay only successful commits, without grants, offers, reads or pins.
Reconstruct a branch by attaching the observed reused length to the last
compatible write under the same short prefix label. Use the observed P
window counts and page counts. Identifiers never leave the process.
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import storesize
from pp_store_gap import events
from pp_window_geometry import solve


def reconstruct(name, mode):
    push = {
        e["seq"]: e
        for t, k, e in events(Path("stall", name + ".p.live.txt"), "PP0")
        if k == "push_begun"
    }
    history = defaultdict(list)
    seq = 1
    for _, k, e in events(Path("stall", name + ".d.live.txt"), "TP0"):
        if k != "store_push" or e["result"] != "stored":
            continue
        p = push[e["seq"]]
        assert p["len"] == e["len"] and p["sid"] == e["sid"]
        n = int(e["len"]) // storesize.PAGE
        h = int(e["reused_pages"])
        assert n == h + int(e["new_pages"])
        prev = history[e["sid"]]
        path = next((x[:h] for x in reversed(prev) if len(x) >= h), [])
        assert len(path) == h
        path += [v.to_bytes(8, "big") for v in range(seq, seq + n - h)]
        seq += n - h
        old = [len(x) for x in prev if len(x) < n] + [n]
        ends = solve(
            n,
            int(p["windows"]),
            int(p["in_last_window"]),
            int(p["swa_pages"]),
            old,
            mode,
        )
        assert ends
        yield path, ends, h, int(e["used_pages"])
        prev.append(path)


def trial(mod, records, gb, ratio):
    pages, windows = mod.size_store(
        budget_bytes=int(gb * 8 * 2**30),
        page_bytes=8 * 2**20,
        window_page_bytes=28 * 2**20,
        window_pages=8,
        pages_per_window_page=ratio,
    )
    store = mod.StageLayoutStore(
        page_size=storesize.PAGE,
        pages=pages,
        window_pages=8,
        windows=windows,
        resume_stride_pages=storesize.STRIDE,
    )
    wrong = 0
    for path, ends, h, measured in records:
        lease = store.reserve(
            "", storesize.Tokens(path), with_window=True, window_ends=ends
        )
        assert lease is not None
        store.commit(lease)
        wrong += int(lease.first_new_page != h or store.used_pages != measured)
        assert store.used_pages <= pages and store.used_windows <= windows
    return dict(
        pages=pages,
        windows=windows,
        writes=len(records),
        different=wrong,
        used=store.used_pages,
        active=store.used_windows,
        released=store.stats["superseded_windows"],
        reordered=store.stats.get("window_reclaim_reordered", 0),
        evicted=store.stats["evicted_pages"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("names", nargs="+")
    p.add_argument(
        "--sizes", default="75:12,18:32,18:40,18:48,20:32,20:40,20:48,22:32,22:40,22:48"
    )
    args = p.parse_args()
    mod = storesize.load_store(args.arm)
    wr = None
    for name in args.names:
        for mode in ("prior", "earliest", "latest"):
            records = list(reconstruct(name, mode))
            for pair in args.sizes.split(","):
                gb, ratio = map(int, pair.split(":"))
                row = dict(
                    run=name,
                    mode=mode,
                    gb=gb,
                    ratio=ratio,
                    **trial(mod, records, gb, ratio),
                )
                if wr is None:
                    wr = csv.DictWriter(
                        sys.stdout, fieldnames=list(row), lineterminator="\n"
                    )
                    wr.writeheader()
                wr.writerow(row)
