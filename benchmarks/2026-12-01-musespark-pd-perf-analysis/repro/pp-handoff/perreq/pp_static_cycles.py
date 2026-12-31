"""Audit static P/D streaming windows against the decode clock.

Run in a collection directory with static/metrics.py and pp_static_intervals.py
importable. Join TP lanes by ordinal within a single decode worker. Count all
draft starts during each client's streamed interval, including unrelated work.
Even this upper bound must be able to account for all emitted tokens if the
client sees generation live. The optional endpoint allowance handles the first
and last step. A pass is necessary but cannot prove request association.
Summaries only. Never report a per-request decode rate from an infeasible join.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import statistics as st

import metrics
from pp_static_intervals import server_role


DEFAULT_MARKER = "dflash_draft_worker_"


def draft_starts(events, ranks=8, marker=DEFAULT_MARKER):
    if not marker or not marker.strip():
        raise ValueError("an explicit draft marker is required")
    lanes = defaultdict(list)
    for e in events:
        if e["ph"] != "X" or not e["name"].startswith(marker):
            continue
        if not e["name"].endswith("_fwd") or server_role(e["pid"]) != "D":
            continue
        lanes[e["pid"], e["tid"]].append((e["ts"] / 1e6, e["name"]))
    if len(lanes) != ranks or ranks <= 0:
        raise ValueError("unexpected draft lane count")
    starts = []
    for part in zip(*(sorted(rows) for rows in lanes.values()), strict=True):
        if len({item[1] for item in part}) != 1:
            raise ValueError("draft lane disagreement")
        t = st.median(x[0] for x in part)
        if starts and t <= starts[-1][0]:
            raise ValueError("nonmonotone wave")
        starts.append((t, part[0][1]))
    return starts


def audit(groups, visits, ticks, width, margin=0.002, allowance=2):
    if margin < 0 or allowance < 0 or width <= 0:
        raise ValueError("invalid bounds")
    times = [t for t, _ in ticks]

    def count(left, right):
        return bisect_left(times, right) - bisect_left(times, left)

    sums = Counter()
    assigned = set()
    for phase in visits:
        group = groups[phase]
        base = group["begin"]["epoch"]
        finish = group["end"]["epoch"]
        if finish <= base:
            raise ValueError("invalid visit clock")
        window = set(range(bisect_left(times, base), bisect_left(times, finish)))
        if not window or assigned.intersection(window):
            raise ValueError("no cycles or overlapping visits")
        assigned.update(window)
        sums["draft_cycles"] += len(window)
        for x in group["rows"].values():
            if x["osl"] <= 1 or x["span"] <= 0:
                sums["ineligible"] += 1
                continue
            end = base + x["end"]
            steps = count(end - x["span"] - margin, end + margin)
            sums["requests"] += 1
            sums["under_10ms"] += int(x["span"] < 0.01)
            sums["no_step"] += int(steps == 0)
            sums["infeasible"] += int(x["osl"] - 1 > (steps + allowance) * width)
    return dict(sums)


def read(name, count, ranks, marker=DEFAULT_MARKER):
    groups = metrics.load(name)
    visits = (metrics.groups["cold"] + metrics.groups["repeat"])[:count]
    metrics.validate(groups, ["warmup", *visits])
    with gzip.open(Path("stall", name + ".trace.json.gz")) as f:
        ticks = draft_starts(json.load(f), ranks, marker)
    return groups, visits, ticks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+")
    p.add_argument(
        "--width",
        type=int,
        required=True,
        help="Maximum emitted tokens per verification step",
    )
    p.add_argument(
        "--marker",
        default=DEFAULT_MARKER,
        help="Exact event prefix. Verify the program occurs once per step on every rank.",
    )
    p.add_argument("--ranks", type=int, default=8)
    p.add_argument("--visits", type=int, choices=range(1, 7), default=6)
    p.add_argument("--margin-ms", nargs="+", type=float, default=[2, 20])
    a = p.parse_args()
    for job in a.jobs:
        data = read(job, a.visits, a.ranks, a.marker)
        for ms in a.margin_ms:
            print(job, ms, audit(*data, a.width, ms / 1000))


if __name__ == "__main__":
    main()
