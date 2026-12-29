"""Count measured PP write-slot time, prefix offers and recalls by path length.
Use rank_log29.py's output and the original client profile. Trace intervals
overlap across slots. Expose no request or session identifiers.
"""

import argparse
from collections import Counter
from pathlib import Path

from miss_ledger29 import analyze, log_rows


def measure(run, minimum):
    folder = Path("ex29-final-events") / run
    [src] = folder.glob("*prefill*.part")
    totals = Counter()
    short = Counter()
    sizes = []
    starts = {}
    prior = -1
    lookup = {}
    for t, z in log_rows(src):
        ev = z["ev"]
        if ev == "push_proposed" and int(z["len"]) < minimum:
            prior = t
        if ev == "host_evict":
            key = z["sid"], int(z["before"]), float(z["at"])
            lookup[key] = key[-1] - prior
        if ev == "push_begun":
            assert z["seq"] not in starts
            starts[z["seq"]] = z
        if ev == "push_done":
            st = starts[z["seq"]]
            assert (st["len"], st["sid"]) == (z["len"], z["sid"])
            tokens = int(z["len"])
            counts = {
                "writes": 1,
                "tokens": tokens,
                "windows": int(st["windows"]),
                "stored": int(z["stored"]),
                "slot_seconds": float(z["secs"]),
            }
            totals.update(counts)
            if tokens < minimum:
                short.update(counts)
        if ev == "recall_done" and int(z["pulled"]):
            tokens = 256 * int(z["pages"])
            sizes.append(tokens)
            totals["recalls"] += 1
            if tokens < minimum:
                short["recalls"] += 1
    for f in folder.glob("*decode*.part"):
        for t, z in log_rows(f):
            if z["ev"] == "store_offer" and int(z["offered_pages"]) > 0:
                totals["offers"] += 1
                if int(z["offered_pages"]) * 256 < minimum:
                    short["offers"] += 1
    print("minimum", minimum, "minimum completed recall", min(sizes, default=None))
    for k in totals:
        print(
            k,
            round(short[k], 3),
            round(totals[k], 3),
            round(100 * short[k] / totals[k], 3),
        )
    cohort = [
        v
        for v in analyze(run).values()
        if v.projected >= 65536 and v.matched and not v.seen and v.same and v.strict
    ]
    gaps = [
        lookup[v.sid, v.before, v.evicted] for v in cohort if v.n < 4 and not v.proposed
    ]
    print(
        "strict, slots open with no nomination at that length", len(cohort), len(gaps)
    )
    for window in [3, 5, 10]:
        print(
            "preceding short proposal in PP0 log, seconds",
            window,
            sum(0 <= t <= window for t in gaps),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--minimum", type=int, default=4096)
    measure(**vars(parser.parse_args()))
