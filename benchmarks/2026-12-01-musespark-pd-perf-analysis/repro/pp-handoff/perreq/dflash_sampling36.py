"""Audit real, filtered DFlash2 acceptance and its device trace.

This reader is specific to the sampled, unfused trace labels on 94cf4849a3.
It rejects greedy, synthetic and unrecognized trace layouts. Inputs stay local.
"""

import argparse
import collections
import gzip
import json
import statistics
from pathlib import Path

import orjson


def acceptance(event, proposals, golden):
    if (event["total"] != 80 or event["errors"] not in (None, 0)
            or not event["stable"] or event["metrics_count"] != 2):
        raise ValueError("Incomplete request or endpoint coverage")
    counters = event["counters"]
    if counters["num_requests"] != event["total"]:
        raise ValueError("Request count mismatch")
    steps = counters["spec_verify_calls"]
    accepted = counters["generation_tokens"] - steps - counters["num_requests"]
    if (not steps or steps < 0 or not 0 <= accepted <= proposals * steps
            or [accepted, steps] != event["counted"]
            or not all(int(v) == v for v in counters.values())):
        raise ValueError("Invalid verification or token counters")
    realized = 1 + accepted / steps
    ratio = round(realized / golden, 4)
    return dict(accepted=int(accepted), calls=int(steps), al=round(realized, 4),
                ratio=ratio, in_band=0.95 <= ratio <= 1.05)


def measure(events, start, stop):
    """Use one complete row-selection to next-selection interval per cycle."""
    marks = [i for i, (_, _, name) in enumerate(events) if name.startswith("spec_ops_L267_")]
    if len(marks) < 2:
        raise ValueError("Expected sampled DFlash2 program order")
    kinds = ("spec_ops_L267_", "unquant_", "dflash2_", "unquant_", "spec_ops_L933_", "dflash_L")
    out = []
    for i, j in zip(marks, marks[1:]):
        rows = [(s, d, name) for s, d, name in events[i:j] if "_fwd" in name]
        if not (start <= events[i][0] < events[j][0] < stop):
            continue
        if len(rows) != len(kinds) or not all(
            name.startswith(expected) for (_, _, name), expected in zip(rows, kinds)
        ):
            continue
        dt = events[j][0] - events[i][0]
        if not (0 < dt < 50_000):
            continue
        sel, draft, sample, target, accept, write = [x[1] for x in rows]
        extra = dt - sum(x[1] for x in rows)
        if extra < -len(rows):
            raise ValueError("Overlapping device intervals")
        out.append(((rows[1][2], rows[3][2]), (dt, sel, draft, sample, target, accept, write, extra)))
    if not out:
        raise ValueError("No complete, recognized cycles")
    label, count = collections.Counter(k for k, _ in out).most_common(1)[0]
    selected = [v for k, v in out if k == label]
    names = "cycle select draft sample target accept write other".split()
    result = dict(zip(names, (statistics.mean(v) for v in zip(*selected))))
    return (len(marks), len(out), count), result


def summarize(trace, window):
    start, stop = window["ix"]
    if not (0 < stop - start < 3600):
        raise ValueError("Invalid interval")
    start *= 1e6
    stop *= 1e6
    with gzip.open(trace, "rb") as handle:
        data = orjson.loads(handle.read())
    tracks = {(v["pid"], v["tid"]) for v in data if v.get("ph") == "M"
              and v["name"] == "thread_name"
              and v["args"]["name"].startswith("tpu-execution:")}
    by_track = collections.defaultdict(list)
    for row in data:
        key = (row.get("pid"), row.get("tid"))
        if (row.get("ph") == "X" and key in tracks and
                start <= row["ts"] < stop):
            by_track[key].append((row["ts"], row["dur"], row["name"]))
    del data
    decoder = [sorted(v) for v in by_track.values()
               if any(name.startswith("spec_ops_L933_") for _, _, name in v)]
    if len(decoder) != 8:
        raise ValueError("Expected a single TP8 decode worker")
    counts, times = zip(*(measure(items, start, stop) for items in decoder))
    for col in zip(*counts):
        if max(col) - min(col) > 2:
            raise ValueError("Rank counts differ, inspect the trace")
    us = {k: round(statistics.mean(x[k] for x in times), 2) for k in times[0]}
    return {"selection_complete_dominant_per_rank": counts[0], "mean_us": us}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("score", type=Path)
    ap.add_argument("windows", type=Path)
    ap.add_argument("trace", type=Path)
    ap.add_argument("--proposals", type=int, choices=[3, 7], required=True)
    args = ap.parse_args()
    event = json.loads(args.score.read_text())
    # Muse DFlash2, default-default identity, standard verification.
    check = acceptance(event, args.proposals, {3: 3.06, 7: 4.05}[args.proposals])
    std = event["results"]["standard"]
    if (check["ratio"] != std["ratio"] or check["al"] != std["acceptance_length"]
            or check["in_band"] != (std["status"] == "pass")):
        raise ValueError("Acceptance disagrees with replay client")
    print(json.dumps(check))
    print(json.dumps(summarize(args.trace, json.loads(args.windows.read_text()))))


if __name__ == "__main__":
    main()
