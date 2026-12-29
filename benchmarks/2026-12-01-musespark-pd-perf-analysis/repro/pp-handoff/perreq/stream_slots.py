"""Measure client occupancy, then compute the demand for a target throughput.

Supply CHIPS,DECODE_CHIPS,CLIENTS,SECONDS,PROFILE for each replay. Use auto
for client-boundary timing. Compare the duration with the benchmark. Perfetto
is needed separately for device occupancy. Each stream interval starts when
the client saw the first token and ends when the request completed. Buffering
can hide service time. Inputs are inclusive of cached tokens.
"""

import argparse
from collections import defaultdict
from math import ceil
from statistics import fmean

from target_mix import extract, fmt, p90


def occupancy(rows):
    events = defaultdict(int)
    first = min(row.start for row in rows)
    stop = max(row.end for row in rows)
    duration = stop - first
    for row in rows:
        begin = row.start + row.ttft
        if row.end > begin:
            events[begin] += 1
            events[row.end] -= 1
    n = 0
    last = first
    counts = defaultdict(float)
    for t, change in sorted(events.items()):
        counts[n] += t - last
        n += change
        last = t
    counts[n] += stop - last
    assert n == 0 and abs(sum(counts.values()) - duration) < 1e-4
    return duration, dict(sorted(counts.items()))


def percentile(counts, p):
    remaining = p * sum(counts.values())
    for n, weight in counts.items():
        remaining -= weight
        if remaining <= 0:
            return n
    raise ValueError(p)


def report(spec, target):
    raw_chips, raw_decode, clients, seconds, profile = spec.split(",", 4)
    chips, decode, clients = map(int, (raw_chips, raw_decode, clients))
    if not 0 < decode <= chips or not clients > 0 or not target > 0:
        raise ValueError("Invalid chip count, client count or throughput")
    turns, omitted = extract(profile)
    rows = list(turns.values())
    span, counts = occupancy(rows)
    duration = span if seconds == "auto" else float(seconds)
    if abs(duration - span) > 5:
        raise ValueError("Check benchmark duration and phase boundaries")
    rate = len(rows) / duration
    total = fmean(v.total for v in rows)
    out = fmean(v.output for v in rows)
    new = fmean(v.new for v in rows)
    per_stream = fmean(max(0, v.generation) for v in rows)
    active = sum(n * t for n, t in counts.items()) / duration
    assert abs(active - rate * per_stream) < 1e-5
    goal = target * chips / total
    streams = goal * per_stream
    at_target = sum(t for n, t in counts.items() if n >= ceil(streams)) / span
    print(
        "complete, omitted and duration", len(turns), dict(omitted), round(duration, 3)
    )
    print(
        "total output per chip P90 output tokens per stream-second",
        *fmt(total * rate / chips, out * rate / chips, p90(rows), out / per_stream),
    )
    print(
        "mean streams, per serving chip, per decode chip, time-weighted p10 p50 p90",
        *fmt(active, active / chips, active / decode),
        *[percentile(counts, k / 10) for k in (1, 5, 9)],
    )
    print(
        "actual req/s, new input/s, mean pre-first-token requests",
        *fmt(rate, rate * new, rate * fmean(v.ttft for v in rows)),
    )
    # Equivalent demand at unchanged traffic mix and service. Increasing client
    # count in a real replay will change context, queueing and per-stream speed.
    print(
        "target req/s, new input/s, mean streams, observed time share at or above, client equivalent",
        *fmt(goal, goal * new, streams, at_target, clients * goal / rate),
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("target", type=float)
    args.add_argument("replays", nargs="+")
    opt = args.parse_args()
    for index, item in enumerate(opt.replays, 1):
        print("replay", index)
        report(item, opt.target)
