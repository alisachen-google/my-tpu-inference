"""Paired recomputation by age, resampling entire source traces.

Lengths bound the comparison. Neither a common predecessor nor elapsed
time alone establishes KV identity, eviction or causality.
"""

import argparse
import json
from collections import defaultdict
from statistics import mean

import numpy as np

from paired_recency import band, history


def incomplete_sources(path):
    """Find sources with incomplete, non-cancelled profiling records."""
    bad = set()
    with open(path) as lines:
        for line in lines:
            rec = json.loads(line)
            meta = rec["metadata"]
            if meta["benchmark_phase"] != "profiling" or meta.get("was_cancelled"):
                continue
            metrics = rec.get("metrics") or {}
            required = ("input_sequence_length", "output_sequence_length", "time_to_first_token")
            if any(not (metrics.get(key) or {}).get("value") for key in required):
                bad.add(meta["source_trace_id"])
    return bad


def groups(left, right, lag=120, tolerance=5, common=False):
    a, prior_a = history(left)
    b, prior_b = history(right)
    by_age = defaultdict(list)
    if common:
        begin = max(min(t.start for t in rows.values()) for rows in (a, b))
        end = min(max(t.end for t in rows.values()) for rows in (a, b))
        if begin >= end:
            raise ValueError("Measurement windows do not overlap")

    for key in sorted(a.keys() & b.keys(), key=repr):
        x, y = a[key], b[key]
        if common and (min(x.start, y.start) < begin or max(x.end, y.end) > end):
            continue
        if x.output != y.output or abs(x.prompt - y.prompt) > tolerance:
            continue
        entry = (key[2], x, y)
        tag = band(prior_a.get(key), prior_b.get(key), lag)
        by_age["all"].append(entry)
        by_age[tag].append(entry)
    return by_age


def report(items, seed=20261230):
    """Resample sums over source traces, returning paired means per turn."""
    packed = defaultdict(lambda: [0, 0, 0])
    for k, l, r in items:
        row = packed[k]
        row[0] += 1
        row[1] += l.new - r.new
        row[2] += l.ttft - r.ttft
    data = np.asarray(list(packed.values()))
    rng = np.random.default_rng(seed)
    n = len(data)
    sums = np.stack(
        [data[rng.integers(n, size=(100, n))].sum(axis=1) for _ in range(50)]
    ).reshape(-1, 3)
    intervals = np.percentile(sums[:, 1:] / sums[:, :1], [2.5, 97.5], axis=0)
    left = [x for _, x, _ in items]
    right = [x for _, _, x in items]
    return {
        "pairs": len(items),
        "source traces": n,
        "new mean": [round(mean(x.new for x in a), 1) for a in [left, right]],
        "delta sum": int(data[:, 1].sum()),
        "mean delta CI": intervals[:, 0].round(1).tolist(),
        "TTFT delta": round(float(data[:, 2].sum()) / len(items), 3),
        "TTFT CI": intervals[:, 1].round(3).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("--lag", type=int, default=120)
    parser.add_argument("--tolerance", type=int, default=5)
    parser.add_argument("--common", action="store_true", help="Only fully contained pairs")
    args = parser.parse_args()
    g = groups(args.left, args.right, args.lag, args.tolerance, args.common)
    excluded = incomplete_sources(args.left) | incomplete_sources(args.right)
    print("sources with incomplete turns", len(excluded))
    for tag, items in sorted(g.items()):
        print(tag, report(items))
        kept = [x for x in items if x[0] not in excluded]
        if excluded and kept:
            print(tag, "clean sources only", report(kept))
