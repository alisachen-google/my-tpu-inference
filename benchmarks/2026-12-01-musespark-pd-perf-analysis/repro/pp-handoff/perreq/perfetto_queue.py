"""Join a Muse 1P:2D CDK Perfetto trace, rank-zero prefill log and AgentX records.

Run from ubench-muse with ijson installed. Example:
    python3 perreq/perfetto_queue.py g-pp1 g-sp1

Inputs per run are stall/NAME.trace.json.gz (the CDK debugging/perfetto file),
stall/NAME.prefill.gz (diag-prefill), and perreq/NAME.jsonl (profile_export).
Emits only aggregates. Give PP first for the paired comparison.
"""
import argparse
import collections
import datetime
import gzip
import json
import math
import re
import statistics

import ijson


def read_requests(name):
    rows = {}
    with open(f"perreq/{name}.jsonl") as stream:
        for line in stream:
            r = json.loads(line)
            m, v = r["metadata"], r["metrics"]
            if m["benchmark_phase"] != "profiling" or m["was_cancelled"]:
                continue
            k = (m["conversation_id"], m["turn_index"])
            if k in rows:
                raise ValueError("Expected unique conversation and turn pairs")
            rows[k] = dict(
                trace=(m["source_trace_id"], m["source_outer_idx"], m["agent_depth"]),
                start=m["request_start_ns"] // 10**9,
                end=m["request_end_ns"] // 10**9,
                prompt=v["input_sequence_length"]["value"],
                output=v["output_sequence_length"]["value"],
                hit=v["usage_prompt_cache_read_tokens"]["value"],
                ttft=v["time_to_first_token"]["value"] / 1000,
            )
    return rows


def forward_seconds(name, start, end):
    # Intersect the union of forward executions on each TPU track with UTC
    # seconds. Include draft forwards, exclude compiles. Times are microseconds.
    tracks = collections.defaultdict(list)
    with gzip.open(f"stall/{name}.trace.json.gz") as stream:
        for event in ijson.items(stream, "item"):
            if event["ph"] != "X" or "server-0-0-" not in event["pid"]:
                continue
            if "fwd" not in event["name"] or event["name"].startswith("Compile:"):
                continue
            t = event["ts"]
            first = max(t, start * 10**6)
            last = min(t + event["dur"], end * 10**6)
            if last > first:
                tracks[event["tid"]].append((first / 1e6, last / 1e6))
    if len(tracks) != 8:
        raise ValueError(f"Expected 8 prefill execution tracks, got {len(tracks)}")
    busy = collections.Counter()
    for spans in tracks.values():
        previous = start
        for s, e in sorted(spans):
            s = max(s, previous)
            for second in range(int(s), math.ceil(e)):
                elapsed = max(0, min(e, second + 1) - max(s, second))
                busy[second] += elapsed / len(tracks)
            previous = max(previous, e)
    return busy


def batches(name, start, end):
    by_second = collections.defaultdict(list)
    day = start - start % 86400
    fields = ["#queue-req", "full token usage", "#new-token", "#host-hit-token",
              "#hbm-hit-token", "#inflight-req"]
    with gzip.open(f"stall/{name}.prefill.gz", "rt", errors="replace") as stream:
        for line in stream:
            if "Prefill batch" not in line:
                continue
            if " PP0 " not in line[:48] and " TP0 " not in line[:48]:
                continue
            dt = datetime.datetime.fromisoformat(line[1:20])
            t = int(dt.replace(tzinfo=datetime.timezone.utc).timestamp())
            if day <= t and start <= t < end:
                by_second[t].append([float(re.search(re.escape(k) + r": ([\d.]+)", line)[1])
                                     for k in fields])
    return by_second


def summarize(name, records):
    start = min(r["start"] for r in records.values())
    end = max(r["end"] for r in records.values())
    fwd = forward_seconds(name, start, end)
    by_second = batches(name, start, end)
    print(name, "window s", end - start, "forward %", round(100 * sum(fwd.values()) / (end - start), 2))
    groups = collections.defaultdict(list)
    last = start - 3
    for t in range(start, end):
        rows = by_second[t]
        if rows:
            queue, usage, _, _, _, transfers = map(statistics.mean, zip(*rows))
            last = t
        # Use the last observed queue for up to two empty seconds. Empty
        # seconds still contribute zero tokens and zero launches.
        if t - last > 2:
            continue
        key = "0-4" if queue < 5 else "5-14" if queue < 15 else "15-29" if queue < 30 else "30+"
        x = [fwd[t], queue, usage, len(rows),
             *(sum(r[i] for r in rows) for i in (2, 3, 4)), transfers]
        groups[key].append(x)
        if queue >= 5:
            groups["5+"].append(x)
        groups["total"].append(x)
    print("queue seconds fwd_fraction mean_queue locked_fraction batches/s new/s host/s hbm/s transfers")
    for key in ("0-4", "5-14", "15-29", "30+", "5+", "total"):
        rows = groups[key]
        if rows:
            print(key, len(rows), *[round(statistics.mean(col), 4) for col in zip(*rows)])


def compare(pp, sp):
    paired = [(pp[k], sp[k]) for k in pp.keys() & sp.keys()
              if pp[k]["trace"] == sp[k]["trace"] and pp[k]["output"] == sp[k]["output"]]
    if not paired:
        raise ValueError("No comparable turns")
    print("matched", len(paired), "max prompt delta", max(abs(p["prompt"] - s["prompt"]) for p, s in paired))
    for label, accept in [("all", lambda x: True), ("equal hits", lambda x: x == 0),
                          ("PP fewer hits", lambda x: x > 0), ("PP more hits", lambda x: x < 0),
                          ("PP short by >50K", lambda x: x > 50000)]:
        rows = [(p, s) for p, s in paired if accept(s["hit"] - p["hit"])]
        if not rows:
            continue
        print(label, len(rows), "SP minus PP hits", sum(s["hit"] - p["hit"] for p, s in rows),
              "mean TTFT PP, SP", *[round(statistics.mean(x["ttft"] for x in col), 3)
                                     for col in zip(*rows)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pp")
    parser.add_argument("sp")
    args = parser.parse_args()
    records = [read_requests(n) for n in (args.pp, args.sp)]
    compare(*records)
    for n, rows in zip((args.pp, args.sp), records):
        summarize(n, rows)
