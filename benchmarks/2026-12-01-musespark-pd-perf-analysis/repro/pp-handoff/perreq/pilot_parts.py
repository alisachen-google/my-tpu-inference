"""Compare fused TP8 intervals on two contemporaneous 1P:2D pilots.

Run with ARM_A ARM_B TIMED_SECONDS from the directory containing stall/ and
perreq/. The two arms must share a replay, date, metrics and decode recipe.
We use only the overlapping timed interval, excluding drain. Shared-load
weights are descriptive. The client profiles do not identify a decoder.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from decoder_gaps import sec
from fused_pair_service import combine, service, stats
from fused_slow_parts import events, group, turns


def window(names, seconds):
    bounds = [
        tuple(map(sec, Path("stall", name + ".collect.txt").read_text().split()[2:5:2]))
        for name in names
    ]
    if min(y - x for x, y in bounds) < seconds - 1:
        raise ValueError("Insufficient coverage for requested duration")
    start = max(x for x, _ in bounds)
    end = min(min(x + seconds, y) for x, y in bounds)
    if not 300 < end - start <= 3600:
        raise ValueError("Require between 300 and 3600 shared seconds")
    print("shared first timestamps, end, sizes", start, end, bounds)
    return start, end


def steps(names, start, end):
    with ProcessPoolExecutor(4) as pool:
        tasks = {
            n: [pool.submit(service, (n, r)) for r in ("decode", "decode2")]
            for n in names
        }
        parts = {n: [job.result() for job in tasks[n]] for n in names}
    print("arm matching steps running transfers unquant_ms draft_ms spec_ms "
          "copy_ms other_ms empty_ms total_ms")
    for warm in (0, 180, 300):
        x, y = [combine(n, parts[n], start + warm, end) for n in names]
        print("offset", warm)
        for data in (x, y):
            raw = data["raw"]
            if raw["steps"] > 0 and abs(raw["unquant_parts"] / raw["steps"] - 1) >= 0.05:
                raise ValueError("Missing fused target markers")
        for level in ("raw", "load", "context", "balance"):
            weights = {
                k: min(x[k]["steps"], y[k]["steps"])
                for k in x.keys() & y.keys()
                if (k if isinstance(k, str) else k[0]) == level
                and min(x[k]["seconds"], y[k]["seconds"]) >= 5
            }
            if weights:
                for n, data in zip(names, (x, y)):
                    common = {"raw": data["raw"]["steps"]} if level == "raw" else weights
                    print(n, level, *stats(data, common), flush=True)


def shared_turns(names, start, end):
    with ProcessPoolExecutor(4) as pool:
        tasks = {
            n: [pool.submit(events, n, r, start, end) for r in ("decode", "decode2")]
            for n in names
        }
        roles = {n: [job.result() for job in jobs] for n, jobs in tasks.items()}
    for warm in (0, 180):
        data = {n: turns(n, start + warm, end, roles[n]) for n in names}
        x, y = data.values()
        common = sorted(k for k in x.keys() & y.keys() if x[k][2] == y[k][2])
        print("common", len(common), "offset", warm,
              "lower_ms steps irregular mean_ms target draft other gap_target gap_draft gap_other")
        if len(common) < 10:
            continue
        for label in [*names, "all"]:
            keys = common
            if label != "all":
                keys = sorted(common, key=lambda k: data[label][k][3])[:len(common) // 10]
            for n in names:
                group(n, label, keys, data[n], roles[n])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs=2)
    parser.add_argument("seconds", type=int)
    args = parser.parse_args()
    start, end = window(args.arms, args.seconds)
    steps(args.arms, start, end)
    shared_turns(args.arms, start, end)
