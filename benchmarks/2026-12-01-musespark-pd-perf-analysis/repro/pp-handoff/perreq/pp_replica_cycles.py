"""Conservative streaming check for simultaneous decode replicas.

Use a normalized Exos trace and the sibling static metrics reader. Each request
stays on one replica. Give it every draft step of the busiest possible replica
during its span, even when the step belongs to a different request. Also test a
looser bound pooling all replicas. A pass cannot prove that streaming was live.
"""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import re

import metrics


@dataclass(frozen=True)
class Clock:
    early: tuple
    late: tuple

    def count(self, start, stop):
        """Any TP lane may set the clock, including skew across a boundary."""
        if stop <= start:
            raise ValueError("invalid timing window")
        return bisect_left(self.early, stop) - bisect_left(self.late, start)


def clocks(events, replicas=2, ranks=8):
    if replicas <= 0 or ranks <= 0:
        raise ValueError("invalid mesh")
    lanes = defaultdict(lambda: defaultdict(list))
    for e in events:
        name = e["name"]
        if (
            e["ph"] != "X"
            or not name.startswith("dflash_draft_worker_")
            or not name.endswith("_fwd")
        ):
            continue
        m = re.fullmatch(r"dflash_draft_worker_L(\d+)_split(\d+)_fwd", name)
        if not m:
            raise ValueError("unexpected draft marker")
        lanes[e["pid"]][e["tid"]].append((e["ts"] / 1e6, m[1], int(m[2])))
    if len(lanes) != replicas:
        raise ValueError("unexpected number of draft workers")
    result = []
    for worker in lanes.values():
        if len(worker) != ranks:
            raise ValueError("unexpected number of TP lanes")
        early, late = [], []
        offset = None
        for wave in zip(*(sorted(v) for v in worker.values()), strict=True):
            # Compilations assign local split IDs. Require a *constant*
            # per-lane offset across all batches, including warmup.
            ids = tuple(x[2] - wave[0][2] for x in wave)
            if offset is None:
                offset = ids
            if ids != offset or len({x[1] for x in wave}) != 1:
                raise ValueError("draft lanes disagree")
            lo = min(x[0] for x in wave)
            hi = max(x[0] for x in wave)
            if early and (lo <= early[-1] or hi <= late[-1]):
                raise ValueError("nonmonotone draft clock")
            early.append(lo)
            late.append(hi)
        result.append(Clock(tuple(early), tuple(late)))
    return result


def bound(groups, visits, workers, width, margin=0.02, allowance=2):
    if width <= 0 or margin < 0 or allowance < 0 or not workers:
        raise ValueError("invalid audit settings")
    stats = Counter()
    end = None
    for visit in visits:
        group = groups[visit]
        base, finish = (group[k]["epoch"] for k in ("begin", "end"))
        if end is not None and end > base:
            raise ValueError("overlapping visits")
        end = finish
        counts = [c.count(base, finish) for c in workers]
        if not all(counts):
            raise ValueError("missing worker in visit")
        stats["waves"] += sum(counts)
        for row in group["rows"].values():
            if row["osl"] <= 1 or row["span"] <= 0:
                stats["ineligible"] += 1
                continue
            stop = base + row["end"]
            spans = [
                c.count(stop - row["span"] - margin, stop + margin) for c in workers
            ]
            need = row["osl"] - 1
            stats["eligible"] += 1
            stats["under_10ms"] += row["span"] < 0.01
            stats["none"] += not any(spans)
            stats["single_infeasible"] += need > width * (max(spans) + allowance)
            stats["pooled_infeasible"] += need > width * (sum(spans) + allowance)
    return dict(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+")
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--replicas", type=int, default=2)
    parser.add_argument("--ranks", type=int, default=8)
    parser.add_argument("--margin-ms", type=float, default=20)
    args = parser.parse_args()
    for name in args.jobs:
        visits = metrics.groups["cold"] + metrics.groups["repeat"]
        groups = metrics.load(name)
        metrics.validate(groups, ["warmup", *visits])
        with gzip.open(Path("stall", name + ".trace.json.gz")) as f:
            workers = clocks(json.load(f), args.replicas, args.ranks)
        print(name, bound(groups, visits, workers, args.width, args.margin_ms / 1000))


if __name__ == "__main__":
    main()
