"""Account for TPU activity and DRAM backup intervals by static visit.

Run from a private PP8 (one prefill, one decode) static collection with
the sibling static/metrics.py importable. No input or completion text leaves
this script. It consumes the normalized trace and TP/PP logs in stall/.
"""

import argparse
import datetime
import gzip
import json
from pathlib import Path
import re

import metrics


def gaps(events, start, end):
    """Return gaps across the union of captured device intervals in seconds."""
    holes = []
    edge = start
    for t, stop in sorted(events):
        if t >= end:
            break
        if stop <= start:
            continue
        if t > edge:
            holes.append((edge - start, t - start))
        edge = max(edge, stop)
    if edge < end:
        holes.append((edge - start, end - start))
    return holes


def server_role(pid):
    """Recognize the captured server in an Exos or GKE single-pair trace."""
    for i, role in enumerate(("P", "D")):
        if pid.endswith(f"-0-{i}-exos") or re.search(
            rf"/[^/]+-sglang-server-0-{i}-[a-z0-9]+/sglang-server$", pid
        ):
            return role
    return None


def intervals(name):
    rows = {"P": [], "D": []}
    compile_windows = []
    for e in json.loads(gzip.open(Path("stall", name + ".trace.json.gz")).read()):
        if e["ph"] != "X":
            continue
        t = e["ts"] / 1e6
        stop = t + e["dur"] / 1e6
        if e["name"].startswith("Compile:"):
            compile_windows.append((t, stop))
            continue
        role = server_role(e["pid"])
        if role:
            rows[role].append((t, stop))
    assert all(rows.values())
    return rows, compile_windows


def observed_pushes(name):
    pushes = []
    for line in gzip.open(Path("stall", name + ".prefill.gz"), "rt", errors="replace"):
        if " PP0 " not in line or "ev=push_done " not in line:
            continue
        data = dict(re.findall(r"(\w+)=([\w.]+)", line))
        # Server timestamps are truncated to the second. Allow ±1 s on both ends.
        t = datetime.datetime.fromisoformat(line[1:20] + "+00:00").timestamp()
        pushes.append((t, float(data["secs"]), int(data["len"]), int(data["stored"])))
    return pushes


def breakdown(name):
    groups = metrics.load(name)
    visits = metrics.groups["cold"] + metrics.groups["repeat"]
    metrics.validate(groups, ["warmup", *visits])
    series, compiles = intervals(name)
    pushes = observed_pushes(name)
    print(name)
    for k in visits:
        run = groups[k]
        start, end = run["begin"]["epoch"], run["end"]["epoch"]
        span = end - start
        assert abs(span - run["end"]["seconds"]) < 0.2
        n = sum(a < end and b > start for a, b in compiles)
        cached = sum(r["cached"] for r in run["rows"].values())
        total = sum(r["osl"] for r in run["rows"].values())
        print(
            k, "client_s", round(span, 4), "cached", cached, "out", total, "compile", n
        )
        for role, events in series.items():
            holes = gaps(events, start, end)
            busy = span - sum(b - a for a, b in holes)
            biggest = sorted(holes, key=lambda pair: pair[0] - pair[1])[:3]
            print(
                role,
                "busy_s",
                round(busy, 4),
                "gaps_s",
                [(round(a, 3), round(b, 3)) for a, b in biggest],
            )
        intersect = [
            (round(t - start, 2), duration, tokens, stored)
            for t, duration, tokens, stored in pushes
            if t + 1 >= start and t - duration - 1 <= end
        ]
        print("intersecting pushes", len(intersect), intersect[:8])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+")
    for job in p.parse_args().jobs:
        breakdown(job)
