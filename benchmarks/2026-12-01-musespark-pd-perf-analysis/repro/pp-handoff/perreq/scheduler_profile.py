"""Summarize one scheduler rank per worker during a client measurement.

The AGG input is an AIPerf server_metrics_export.json file. P/D uses the
text Prometheus snapshots in engine_metrics.txt.gz. The sampling intervals
differ. All queue times include requests whose wait ended in the interval.
The scheduler timers are host wall time, even when waiting on devices.
"""

import gzip
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import orjson

KEEP = set(
    """prefill_effective_tokens evicted_tokens hicache_backup_tokens hicache_dropped_tokens load_back_tokens
scheduler_stage_seconds scheduler_iterations scheduler_process_cpu_seconds scheduler_idle_seconds
num_running_reqs num_queue_reqs num_prefill_inflight_queue_reqs num_prefill_bootstrap_queue_reqs
num_decode_prealloc_queue_reqs num_decode_transfer_queue_reqs kv_transfer_latency_ms kv_transfer_alloc_ms
queue_time_seconds per_stage_req_latency_seconds spec_accept_length spec_verify_calls kv_used_tokens hicache_host_used_tokens
num_requests generation_tokens""".split()
)
GAUGES = {k for k in KEEP if k.endswith("_reqs")} | {
    "spec_accept_length",
    "kv_used_tokens",
    "hicache_host_used_tokens",
}


def filter_key(key, labels):
    if key not in KEEP or any(
        labels.get(k, "0") != "0"
        for k in ("pp_rank", "tp_rank", "moe_ep_rank", "dp_rank")
    ):
        return None
    return ".".join(
        [key]
        + [
            labels[k]
            for k in (
                "category",
                "stage",
                "pool",
                "mode",
                "forward_overlap",
                "is_streaming",
                "reason",
                "cache_source",
            )
            if labels.get(k)
        ]
    )


def agg(file, start, end):
    data = orjson.loads(file.read_bytes())
    window = data["summary"]["phase_time_ranges"]["profiling"]
    assert (
        abs(window["start_ns"] / 1e9 - start) < 2 and end <= window["end_ns"] / 1e9 + 2
    )
    out = {}
    for metric, z in data["metrics"].items():
        if not metric.startswith("sglang:"):
            continue
        for x in z["series"]:
            k = filter_key(metric[7:], x.get("labels", {}))
            if k is None:
                continue
            vs = [
                v
                for v in x["timeslices"]
                if start <= (v["start_ns"] + v["end_ns"]) / 2e9 < end
            ]
            if not vs:
                continue
            assert k not in out, (k, x.get("labels", {}))
            if z["type"] == "gauge":
                out[k] = statistics.fmean(v["avg"] for v in vs)
            elif z["type"] == "counter":
                out[k] = sum(v["total"] for v in vs)
            else:
                for unit in ("sum", "count"):
                    out[k + "_" + unit] = sum(v[unit] for v in vs)
    return {"unified": out}


def pd(file, start, end):
    values = defaultdict(lambda: defaultdict(list))
    with gzip.open(file, "rt") as stream:
        for line in stream:
            stamp, worker, series, v = line.rstrip().split(" ", 3)
            if not start <= float(stamp) < end:
                continue
            name, _, lbl = series.partition("{")
            if not name.startswith("sglang:"):
                continue
            bare = re.sub(r"_(?:total|count|sum)$", "", name[7:])
            k = filter_key(bare, dict(re.findall(r'(\w+)="([^"]*)"', lbl)))
            if k is None:
                continue
            if name.endswith(("_count", "_sum")):
                k += "_" + name.rsplit("_", 1)[1]
            values[worker][k].append((float(stamp), float(v)))
    out = {}
    for worker, record in values.items():
        row = out[worker] = {}
        for k, pairs in record.items():
            pairs.sort()
            if k in GAUGES:
                row[k] = statistics.fmean(v for t, v in pairs)
            else:
                if len(pairs) < 2:
                    continue
                assert all(
                    t2 > t1 and v2 >= v1 for (t1, v1), (t2, v2) in zip(pairs, pairs[1:])
                ), (worker, k)
                row[k] = pairs[-1][1] - pairs[0][1]
                if k == "scheduler_iterations":
                    row["sample_seconds"] = pairs[-1][0] - pairs[0][0]
    return out


def main():
    kind, path, start, end = sys.argv[1:]
    out = {"agg": agg, "pd": pd}[kind](Path(path), float(start), float(end))
    print(json.dumps(out, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
