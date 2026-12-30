"""Measure both AgentX P90 axes from private AIPerf profiles.

Use PYTHONPATH pointing to the reviewed inferencex-e2e checkout. Only aggregate
metrics leave the process. Keep the profiles and the job ledger private.
"""

import argparse
import csv
import math
import statistics
from pathlib import Path

from infx.results.agentic.artifacts import load_records_with_accounting
from infx.results.agentic.common import percentile
from infx.results.agentic.request_metrics import compute_latency_stats


def positive(row, key):
    raw = row["metrics"].get(key)
    if isinstance(raw, dict):
        raw = raw.get("value")
    if raw is None:
        return None
    value = float(raw)
    return value if math.isfinite(value) and value > 0 else None


def summarize(records):
    stats, _ = compute_latency_stats(records)
    times = []
    for row in records:
        latency = positive(row, "request_latency")
        output = positive(row, "output_sequence_length")
        ttft = positive(row, "time_to_first_token")
        if not latency or not output:
            continue
        if not ttft or ttft > latency + 0.001:
            raise ValueError("Cannot attribute a valid E2E observation to its TTFT")
        itl = positive(row, "inter_token_latency")
        times.append((latency / 1000, output, ttft / 1000, itl and itl / 1000))
    if not times or not stats.get("p90_intvty"):
        raise ValueError("Missing end-to-end or inter-token measurements")
    cutoff = 1.0 / stats["p90_e2e_norm_intvty"]
    tail = [(s, o, t, i) for s, o, t, i in times if s / o >= cutoff - 1e-12]
    slow = sum(i is not None and i >= 1 / stats["p90_intvty"] - 1e-12 for _, _, _, i in tail)
    out = {
        "requests": len(records),
        "itl_n": sum(bool(positive(x, "inter_token_latency")) for x in records),
        "e2e_n": len(times),
        "decode_p90": stats["p90_intvty"],
        "e2e_norm_p90": stats["p90_e2e_norm_intvty"],
        "mean_ttft_s": stats["mean_ttft"],
        "e2e_tail_n": len(tail),
        "tail_also_slow_itl": slow,
        "tail_missing_itl": sum(i is None for _, _, _, i in tail),
        "tail_median_output_tokens": statistics.median(o for _, o, _, _ in tail),
        "tail_median_ttft_s": statistics.median(t for _, _, t, _ in tail),
        "tail_mean_ttft_fraction": statistics.mean(t / s for s, _, t, _ in tail),
    }
    for label, first, decode in [
        ("half_ttft", 0.5, 1.0),
        ("decode_10pct_less_time", 1.0, 0.9),
        ("no_ttft", 0.0, 1.0),
    ]:
        ratios = [(first * t + decode * max(s - t, 0.0)) / o for s, o, t, _ in times]
        q = percentile(ratios, 90)
        out["e2e_if_" + label] = 1 / q if q > 0 else None
    return out


def analyze(path, expected):
    rows, accounting = load_records_with_accounting(path)
    vals = summarize(rows)
    for k, v, tol in [
        ("requests", int(expected["requests"]), 0),
        ("decode_p90", float(expected["p90"]), 0.0001),
        ("mean_ttft_s", float(expected["mean_ttft_ms"]) / 1000, 0.0001),
    ]:
        if not math.isclose(vals[k], v, abs_tol=tol):
            raise ValueError(f"Profile mismatch for {k}, {vals[k]} vs {v}")
    if accounting["records_error_dropped"] != int(expected["errors"]):
        raise ValueError("Unexpected client error count")
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in vals.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cost", type=Path)
    ap.add_argument("ledger", type=Path)
    ap.add_argument("profiles", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    names = {}
    for line in args.ledger.read_text().splitlines():
        if not line.strip():
            continue
        n, j, *_ = line.split()
        if Path(n).name != n or names.setdefault(j, n) != n:
            raise ValueError("Invalid local job mapping")
    with args.cost.open() as source:
        rows = list(csv.DictReader(source))
    if not rows or len(set(r["job"] for r in rows)) != len(rows):
        raise ValueError("Expect one record per measured job")
    outputs = []
    for row in rows:
        path = args.profiles / (names[row["job"]] + ".jsonl")
        vals = analyze(path, row)
        outputs.append({
            "job": row["job"], "cluster": row["cluster"], "cc": row["cc"],
            "tokens_per_active_chip": row["tokens_per_active_chip"], **vals,
        })
    with args.output.open("w") as target:
        writer = csv.DictWriter(target, fieldnames=list(outputs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(outputs)


if __name__ == "__main__":
    main()
