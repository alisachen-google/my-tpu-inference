"""Audit AgentX streaming and end-to-end time on matched replay turns.

Run from ubench-muse as python3 perreq/streamcheck.py NAME1 NAME2 [NAME3 ...].
Durations in the export are ms. Client interactivity is the 10th percentile
of positive output token rates. Decode duration measures client delivery and
can be very short when the response was buffered. Never print turn IDs.
"""
import json
import statistics
import sys
from pathlib import Path
from typing import NamedTuple


class Turn(NamedTuple):
    length: int
    rate: float
    chunks: int
    first_ms: float
    stream_ms: float
    latency_ms: float


def load(name):
    rows = {}
    with Path("perreq", name + ".jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            d, metrics = row["metadata"], row["metrics"]
            if d["benchmark_phase"] != "profiling" or d.get("was_cancelled"):
                continue

            def read(key):
                return (metrics.get(key) or {}).get("value") or 0

            length = read("output_sequence_length")
            first = read("time_to_first_token")
            end = read("request_latency")
            if not (length and first and end):
                continue
            itl = read("inter_token_latency")
            rate = read("output_token_throughput_per_user") or (1000 / itl if itl > 0 else 0)
            key = tuple(d[k] for k in ("conversation_id", "turn_index", "source_trace_id",
                                       "source_outer_idx", "agent_depth"))
            if key in rows:
                raise ValueError("duplicate turn in " + name)
            rows[key] = Turn(length, rate, read("http_req_chunks_received"),
                             first, read("decode_duration"), end)
    return rows


def percentile(v, p):
    if not v:
        return "n/a"
    if len(v) == 1:
        return round(v[0], 2)
    return round(statistics.quantiles(v, n=100, method="inclusive")[p - 1], 2)


def report(names):
    data = {name: load(name) for name in names}
    common = set.intersection(*(set(rows) for rows in data.values()))
    same = {k for k in common if len({rows[k].length for rows in data.values()}) == 1}
    print("common", len(common), "same output length", len(same))
    print("group name N no-rate <=1chunk <10ms-stream >1000tok/s p90-rate "
          "p50-rate mean-TTFT-s mean-stream-s mean-total-s p90-total-s")
    for label, test in [
        ("equal", lambda t: True),
        ("rate", lambda t: t.rate > 0),
        ("long", lambda t: t.length >= 1024),
        ("verylong", lambda t: t.length >= 4096),
        ("short", lambda t: t.length <= 256),
    ]:
        keys = [k for k in same if all(test(r[k]) for r in data.values())]
        if not keys:
            continue
        for name, rows in data.items():
            sample = [rows[k] for k in keys]
            rates = [t.rate for t in sample if t.rate > 0]
            print(label, name, len(sample), len(sample) - len(rates),
                  sum(t.chunks <= 1 for t in sample),
                  sum(t.stream_ms < 10 for t in sample),
                  sum(t.rate > 1000 for t in sample),
                  percentile(rates, 10), percentile(rates, 50),
                  *(round(statistics.mean(t[i] for t in sample) / 1000, 3) for i in (3, 4, 5)),
                  percentile([t.latency_ms / 1000 for t in sample], 90))


if __name__ == "__main__":
    report(sys.argv[1:])
