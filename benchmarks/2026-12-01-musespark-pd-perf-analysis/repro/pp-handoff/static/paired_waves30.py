"""Report length caps and leave-one-wave-out sensitivity on paired static runs.

Dropping a completed request after the fact cannot undo the congestion it
caused. Keep both arms intact and omit the same *whole* wave for a diagnostic.
The original all-wave result remains the primary comparison.
"""

import argparse
import json
import statistics as stats
from pathlib import Path

from compare_pp30 import metrics, records


def exposure(arm, scope):
    """Mean observed overlap during generation, one vote per response."""
    active = []
    live_context = []
    cold = []
    user_seconds = 0.0
    wall = 0.0
    for phase in scope:
        group = arm[phase]
        wall += group["end"]["seconds"]
        streams = [
            (r["start"] + r["ttft"], r["start"] + r["ttft"] + r["span"], r["isl"])
            for r in group["rows"].values()
            if r["span"] > 0 and r["osl"] > 1
        ]
        for start, stop, _ in streams:
            user_seconds += stop - start
            count, context = 0.0, 0.0
            for a, b, tokens in streams:
                overlap = max(0.0, min(b, stop) - max(a, start))
                count += overlap / (stop - start)
                context += overlap * tokens / (stop - start)
            assert 0.99999 < count <= len(streams) + 1e-5
            active.append(count)
            live_context.append(context)
        cold.extend(r["ttft"] for r in group["rows"].values())
    if len(active) < 2:
        return {"count": len(active)}
    return {
        "count": len(active),
        "per_request_overlap": round(stats.mean(active), 4),
        "p90_request_overlap": round(
            stats.quantiles(active, n=10, method="inclusive")[8], 4
        ),
        "mean_active_prompt": round(stats.mean(live_context)),
        "user_seconds": round(user_seconds, 4),
        "wall_weighted_active": round(user_seconds / wall, 4),
        "mean_ttft": round(stats.mean(cold), 4),
    }


def study(a, b, chips):
    waves = metrics.groups["repeat"]
    assert len(waves) > 1
    for phase in waves:
        for data in (a, b):
            metrics.validate(data, [phase])
        left = a[phase]["rows"]
        right = b[phase]["rows"]
        assert left.keys() == right.keys()
        assert all(left[i]["prompt"] == right[i]["prompt"] for i in left)
    pairs = [(a[k]["rows"][i], b[k]["rows"][i]) for k in waves for i in a[k]["rows"]]
    agreement = {}
    filters = {
        "span_100ms": lambda r, t: min(r["span"], t["span"]) >= 0.1,
        "span_200ms": lambda r, t: min(r["span"], t["span"]) >= 0.2,
        "uncapped": lambda r, t: not any(d["finish"] == "length" for d in (r, t)),
        "similar_length": lambda r, t: (
            min(r["osl"], t["osl"]) >= 0.9 * max(r["osl"], t["osl"])
        ),
        "same_decoded_answer": lambda r, t: (
            r["answer"] == t["answer"] and "M" not in r["score"] + t["score"]
        ),
    }
    for key, keep in filters.items():
        subset = [
            [(row["osl"] - 1) / row["span"] for row in rows]
            for rows in pairs
            if keep(*rows)
            and min(r["span"] for r in rows) > 0
            and min(r["osl"] for r in rows) > 1
        ]
        if len(subset) < 2:
            continue
        agreement[key] = {
            "count": len(subset),
            "faster": sum(y > x for x, y in subset),
            "median_percent": round(
                100 * stats.median(y / x - 1 for x, y in subset), 3
            ),
            "p90": [
                round(stats.quantiles(v, n=10, method="inclusive")[0], 3)
                for v in zip(*subset)
            ],
        }

    def measure(scope):
        result = metrics.compare(a, b, scope, chips=chips)
        for field in ("before", "after"):
            result[field]["peak_output"] = max(
                r["osl"]
                for k in scope
                for r in (a if field == "before" else b)[k]["rows"].values()
            )
        result["overlap"] = [exposure(arm, scope) for arm in (a, b)]
        return result

    return {
        "below_10_ms": [
            sum(row["span"] < 0.01 for row in group) for group in zip(*pairs)
        ],
        "median_span_ms": [
            round(1000 * stats.median(row["span"] for row in group), 3)
            for group in zip(*pairs)
        ],
        "repeat": measure(waves),
        "by_wave": {k: measure([k]) for k in waves},
        "exclude": {k: measure([p for p in waves if p != k]) for k in waves},
        "paired_rate_diagnostics": agreement,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    p.add_argument("--chips", type=int, choices=(8, 12, 16), required=True)
    args = p.parse_args()
    print(
        json.dumps(study(records(args.left), records(args.right), args.chips), indent=2)
    )
