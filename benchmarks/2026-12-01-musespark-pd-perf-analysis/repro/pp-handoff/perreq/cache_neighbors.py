"""Measure service of short, matched turns during large cache regressions.

The exposure is defined at request start, using only earlier arrivals and
their first-token times. Pending long requests may be stuck in the same queue.
These associations cannot attribute the delay to the long request itself.
"""
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean, quantiles
import sys
from typing import NamedTuple


class Sample(NamedTuple):
    t: float
    size: int
    uncached: int
    output: int
    first: float
    rate: float


def load(name):
    samples = {}
    with Path("perreq", name + ".jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            d, m = row["metadata"], row["metrics"]
            if d["benchmark_phase"] != "profiling" or d.get("was_cancelled"):
                continue
            key = tuple(d[k] for k in ("conversation_id", "turn_index", "source_trace_id",
                                        "source_outer_idx", "agent_depth"))
            assert key not in samples

            def val(k):
                return (m.get(k) or {}).get("value") or 0

            n = val("input_sequence_length")
            c = val("usage_prompt_cache_read_tokens")
            itl = val("inter_token_latency")
            rate = val("output_token_throughput_per_user") or (1000/itl if itl > 0 else 0)
            samples[key] = Sample(d["request_start_ns"]/1e9, n, n-c,
                                  val("output_sequence_length"), val("time_to_first_token")/1e3, rate)
    return samples


def analyze(ref, pp):
    a, b = load(ref), load(pp)
    keys = a.keys() & b.keys()
    assert keys
    paired = [k for k in keys if abs(a[k].size-b[k].size) <= 64 and a[k].output == b[k].output]
    events = [b[k] for k in paired if b[k].uncached - a[k].uncached > 65536]
    start = min(y.t for y in b.values())
    begin = sorted(x.t for x in events)
    end = sorted(x.t + x.first for x in events)
    groups = defaultdict(list)
    print("matched, long regressions", len(paired), len(events))
    for k in paired:
        x, y = a[k], b[k]
        if max(x.uncached, y.uncached) > 4096:
            continue
        pending = bisect_right(begin, y.t) - bisect_right(end, y.t)
        recent = bisect_right(begin, y.t) - bisect_right(begin, y.t - 30)
        band = int((y.t-start)//900)
        for window in ("all", f"quarter{band+1}"):
            groups[window, "pending" if pending else "none"].append((x, y))
        groups["prior30s", "recent" if recent else "none"].append((x, y))
    print("window state pairs TTFT_ref_s PP_s delta_s paired_rates P90_ref PP")
    for key, rows in sorted(groups.items()):
        usable = [(x.rate, y.rate) for x, y in rows if x.rate > 0 and y.rate > 0]
        ttfts = [fmean(v.first for v in vs) for vs in zip(*rows)]
        print(*key, len(rows), *[round(t, 2) for t in (*ttfts, ttfts[1]-ttfts[0])],
              len(usable), *[round(quantiles(v, n=10, method="inclusive")[0], 2)
                             for v in zip(*usable) if len(v) > 1])


if __name__ == "__main__":
    analyze(*sys.argv[1:])
