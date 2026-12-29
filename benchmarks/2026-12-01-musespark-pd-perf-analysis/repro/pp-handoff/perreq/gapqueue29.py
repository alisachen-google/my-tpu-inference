"""Classify gaps after a PP0 batch using client arrivals and decode samples.
Gaps are disjoint. Split at client phase changes and at UTC-second
boundaries. A client waiting for TTFT may have work in other PP stages,
on D, in the network or in the router. An observed queue is a snapshot.
Neither quantity directly measures schedulable work.
"""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from loop_gaps29 import rows
from ppstep_lib import sec


def demand(export):
    events = defaultdict(Counter)
    for line in export.open():
        record = json.loads(line)
        meta = record["metadata"]
        if meta["benchmark_phase"] != "profiling" or meta.get("was_cancelled"):
            continue
        ttft = (record.get("metrics") or {}).get("time_to_first_token")
        if not ttft:
            continue
        assert ttft["unit"] == "ms"
        start = meta["request_start_ns"] / 1e9 % 86400
        end = meta["request_end_ns"] / 1e9 % 86400
        assert start <= end
        cut = min(end, start + ttft["value"] * 0.001)
        events[start]["waiting"] += 1
        events[cut]["waiting"] -= 1
        events[cut]["streaming"] += 1
        events[end]["streaming"] -= 1
    return sorted(events.items())


def decoder(legs, cap):
    counts = []
    pattern = re.compile(
        r"running-req: (\d+).*?#prealloc-req: (\d+), #transfer-req: (\d+).*?#queue-req: (\d+)"
    )
    for leg in legs:
        with leg.open(errors="replace") as f:
            z = defaultdict(list)
            for line in f:
                if " TP0 " not in line[:48] or "Decode batch," not in line:
                    continue
                m = pattern.search(line)
                if m:
                    r, q, x, w = map(int, m.groups())
                    z[int(sec(line[12:20]))].append((r, q, x, w, r >= cap))
            counts.append({s: tuple(map(fmean, zip(*v))) for s, v in z.items()})
    return (
        {
            s: tuple(map(sum, zip(*(d[s] for d in counts))))
            for s in set.intersection(*(set(d) for d in counts))
        }
        if counts
        else {}
    )


def report(name, export, legs, cap):
    log = decoder(legs, cap)
    seen = Counter()
    obs = defaultdict(Counter)
    changes = iter(demand(export))
    at, delta = next(changes)
    for row in rows(name):
        assert row["residual"] >= 0 and row["slot"] >= 0
        pos, end = row["begin"], row["end"]
        while pos < end:
            while at <= pos:
                seen.update(delta)
                at, delta = next(changes, (math.inf, None))
            sec0 = int(pos)
            t = min(end, sec0 + 1, at)
            dt = t - pos
            queued = row["queue"] or row["todo"]
            tags = ["all", "work" if queued else "no-work"]
            if not queued:
                tags.append("bootstrap" if row["boot"] else "no-bootstrap")
                tags.append(
                    "ring drained" if row["residual"] == 0 else "ring in flight"
                )
                tags.append(
                    "waiting "
                    + (
                        "0"
                        if not seen["waiting"]
                        else "1-3"
                        if seen["waiting"] < 4
                        else "4-11"
                        if seen["waiting"] < 12
                        else "12+"
                    )
                )
            for tag in tags:
                z = obs[tag]
                z["secs"] += dt
                z["wait"] += dt * seen["waiting"]
                z["out"] += dt * seen["streaming"]
                z["boot"] += dt * row["boot"]
                if sec0 in log:
                    z["coverage"] += dt
                    for k, v in zip(
                        ("running", "pending", "transfer", "ready", "capped"), log[sec0]
                    ):
                        z[k] += dt * v
            pos = t
    print(
        name,
        "gap s, TTFT, streams, bootstrap, D coverage s, rows, pending, transfer, ready, capped legs",
    )
    for tag, z in sorted(obs.items()):
        print(
            tag,
            *[
                round(v, 2)
                for v in (
                    z["secs"],
                    *(z[k] / z["secs"] for k in ["wait", "out", "boot"]),
                    z["coverage"],
                    *(
                        z[k] / z["coverage"]
                        for k in ("running", "pending", "transfer", "ready", "capped")
                        if z["coverage"]
                    ),
                )
            ],
        )
    return obs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("export", type=Path)
    p.add_argument("legs", type=Path, nargs="*")
    p.add_argument("--cap", type=int, required=True)
    a = p.parse_args()
    report(a.name, a.export, a.legs, a.cap)
