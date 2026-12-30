"""Pair six-turn real-generation runs and print aggregate measures only.

Use plain or gzip sidecar logs from one static run per argument. Pair by
document and turn, validating the input identifiers and token counts. The
resampling intervals describe sensitivity to the document mix of this run.
They do not measure run-to-run variability under a new arrival sequence.
"""

import argparse
import gzip
import json
import random
import statistics as stats
from pathlib import Path

import metrics


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as src:
        data = metrics.parse(src)
    metrics.validate(
        data, ["warmup", *metrics.groups["cold"], *metrics.groups["repeat"]]
    )
    return data


def speeds(a, b, phases):
    docs = []
    for i in sorted(a[phases[0]]["rows"]):
        pairs = []
        for phase in phases:
            left, right = (d[phase]["rows"][i] for d in (a, b))
            if (
                min(left["span"], right["span"]) > 0
                and min(left["osl"], right["osl"]) > 1
            ):
                pairs.append(tuple((r["osl"] - 1) / r["span"] for r in (left, right)))
        docs.append(pairs)

    def p90(values):
        return stats.quantiles(values, n=10, method="inclusive")[0]

    paired = [r for doc in docs for r in doc]
    if len(paired) < 2:
        return {"n": len(paired)}
    draws = random.Random(3172)
    changes = []
    for _ in range(3000):
        sample = [t for doc in draws.choices(docs, k=len(docs)) for t in doc]
        if len(sample) >= 2:
            x, y = zip(*sample)
            changes.append(100 * (p90(y) / p90(x) - 1))
    changes.sort()
    return {
        "n": len(paired),
        "improved": sum(r > l for l, r in paired),
        "median_change_pct": round(100 * stats.median(r / l - 1 for l, r in paired), 3),
        "p90_change_interval_pct": [
            round(changes[int(q * len(changes))], 3) for q in (0.025, 0.975)
        ],
    }


def compare(a, b, chips):
    result = {}
    sets = {k: metrics.groups[k] for k in ("cold", "repeat")}
    sets["both"] = sets["cold"] + sets["repeat"]
    for tag, phases in sets.items():
        row = metrics.compare(a, b, phases, chips=chips)
        row["paired_rates"] = speeds(a, b, phases)
        row["capped_tokens"] = [
            sum(
                r["osl"]
                for p in phases
                for r in data[p]["rows"].values()
                if r["finish"] == "length"
            )
            for data in (a, b)
        ]
        result[tag] = row
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("test", type=Path)
    p.add_argument("--chips", type=int, choices=(8, 12, 16), required=True)
    args = p.parse_args()
    print(
        json.dumps(
            compare(records(args.control), records(args.test), args.chips), indent=2
        )
    )
