"""Measure greedy TP8 TPU execution cycles from the archived static traces.

Require consecutive draft, target, verify and next draft. Skip >=50 ms cycles
or partially recorded windows. Report within-rank medians then median across
ranks. Different acceptance and shape mixes prohibit causal comparisons.
"""

import argparse
import collections
import gzip
import json
from pathlib import Path
import re
from statistics import median

import orjson


LABEL = re.compile(
    r"(dflash_draft_worker_L385|unquant_L918|block_spec_worker_L1179)_split\d+_fwd$"
)
DRAFT, TARGET, VERIFY = (
    "dflash_draft_worker_L385",
    "unquant_L918",
    "block_spec_worker_L1179",
)


def spans(events, lo, hi):
    p = sorted(v for v in events if lo <= v[0] and v[0] + v[1] <= hi)
    result = []
    counts = collections.Counter()
    for i, (ts, dur, name) in enumerate(p):
        if not name.startswith(DRAFT):
            continue
        group = p[i : i + 4]
        labels = [m[1] if (m := LABEL.fullmatch(q[2])) else "" for q in group]
        if labels != [DRAFT, TARGET, VERIFY, DRAFT]:
            counts["incomplete_or_other"] += 1
            continue
        if any(
            x[0] + x[1] > y[0] + 0.01 or x[1] <= 0 for x, y in zip(group, group[1:])
        ):
            counts["overlap"] += 1
            continue
        cycle = group[-1][0] - ts
        if cycle >= 50_000:
            counts["long"] += 1
            continue
        counts["included"] += 1
        result.append(
            (cycle, dur, group[1][1], group[2][1], cycle - sum(q[1] for q in group[:3]))
        )
    return result, counts


def report(trace, windows):
    with gzip.open(trace, "rb") as f:
        events = orjson.loads(f.read())
    tracks = {
        (v["pid"], v["tid"])
        for v in events
        if v.get("ph") == "M"
        and v.get("name") == "thread_name"
        and v["args"]["name"].startswith("tpu-execution:")
    }
    timelines = collections.defaultdict(list)
    for v in events:
        key = (v.get("pid"), v.get("tid"))
        if key in tracks and v.get("ph") == "X":
            timelines[key].append((v["ts"], v["dur"], v["name"]))
    workers = [p for p in timelines.values() if any(q[2].startswith(VERIFY) for q in p)]
    if len(workers) != 8:
        raise ValueError("Expected one TP8 greedy decoder")
    scores = {}
    for phase, (a, b) in windows.items():
        pieces = [spans(p, a * 1e6, b * 1e6) for p in workers]
        if any(not x for x, _ in pieces):
            raise ValueError("Missing greedy triplets")
        medians = [list(map(median, zip(*x))) for x, _ in pieces]
        scores[phase] = {
            "counts": [cnt for _, cnt in pieces],
            "median_us": dict(
                zip(
                    ("cycle", "draft", "target", "verify", "gap"),
                    [round(median(t), 2) for t in zip(*medians)],
                )
            ),
        }
    return scores


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace", type=Path)
    cli.add_argument("windows", type=Path)
    args = cli.parse_args()
    print(json.dumps(report(args.trace, json.loads(args.windows.read_text()))))
