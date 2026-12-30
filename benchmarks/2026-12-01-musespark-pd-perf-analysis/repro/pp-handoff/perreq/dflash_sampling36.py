"""Audit real, filtered DFlash2 acceptance and its device trace.

Use the sampled trace labels of 94cf4849a3, bcf0cf9edd or d66e3aad82.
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


# Program locations are specific to these revisions. The route must also
# match the recorded flags. The block and standard counters come from the
# same bit of arithmetic, so a passing ratio alone cannot select the route.
# The RPA length fix shortened spec_ops by nine lines before the real
# acceptance call. Use explicit pairs for the known locations only.
_ROUTES = {
    "standard": (
        "spec_ops_L267_", "unquant_", "dflash2_", "unquant_", ("spec_ops_L933_", "spec_ops_L924_"), "dflash_L",
    ),
    "step": (
        "dflash_draft_worker_L385_", "spec_ops_L97_", "unquant_", ("spec_ops_L947_", "spec_ops_L938_"), "dflash_L",
    ),
    "block-step": (
        "dflash_draft_worker_L385_", "spec_ops_L97_", "unquant_", "spec_ops_L964_", "dflash_L",
    ),
    "block": (
        "spec_ops_L267_", "unquant_", "dflash2_", "unquant_", "spec_ops_L950_", "dflash_L",
    ),
}


def check_config(config, proposals, route):
    """Check the decode config, including the block verifier, for the tested stacks."""
    a = config["server_args"]
    e = config["runtime_env"]
    if (a["tp_size"] != 8 or a["speculative_algorithm"] != "DFLASH"
            or a["speculative_num_draft_tokens"] != proposals + 1
            or e["SGLANG_SIMULATE_ACC_LEN"] != "-1"
            or e["SGLANG_TPU_DFLASH_FP8_DRAFT"] != "0"
            or e.get("SGLANG_TPU_DFLASH2_MEGAKERNEL", "0") != "0"
            or a.get("speculative_draft_model_quantization") is not None
            or a["kv_cache_dtype"] != "fp8_e4m3"):
        raise ValueError("Expected a BF16 draft on a real TP8 decoder")
    if e.get("SGLANG_TPU_SPEC_BLOCK_VERIFICATION", "0") != ("1" if route in ("block", "block-step") else "0"):
        raise ValueError("Unexpected block verification setting")
    if route != "standard" and a.get("speculative_draft_kv_cache_dtype") is not None:
        raise ValueError("Expected inherited KV")
    if route in ("step", "block-step") and any(
            e.get("SGLANG_TPU_DFLASH_" + k) != "1"
            for k in ("DRAFT_MEGAKERNEL", "FUSED_HEAD_TOPK", "FUSED_KV_WRITER")):
        raise ValueError("Missing step kernel flag")


def measure(events, start, stop, route="standard"):
    """Align at the draft entry for both the split and the fused programs."""
    kinds = _ROUTES[route]
    marks = [i for i, (_, _, name) in enumerate(events) if name.startswith(kinds[0])]
    if len(marks) < 2:
        raise ValueError("Expected sampled DFlash2 program order")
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
        # The step already includes selection and proposal sampling. On
        # this route the standalone second program scatters into the dense
        # vocabulary. Never compare draft alone across the two layouts.
        if route in ("step", "block-step"):
            draft, scatter, target, accept, write = [x[1] for x in rows]
            parts = (draft, scatter, target, accept, write)
        else:
            parts = tuple(x[1] for x in rows)
        extra = dt - sum(x[1] for x in rows)
        if extra < -len(rows):
            raise ValueError("Overlapping device intervals")
        out.append(((rows[-5][2], rows[-3][2]), (dt, *parts, extra)))
    if not out:
        raise ValueError("No complete, recognized cycles")
    label, count = collections.Counter(k for k, _ in out).most_common(1)[0]
    selected = [v for k, v in out if k == label]
    names = "cycle select draft sample target accept write other".split()
    if route in ("step", "block-step"):
        names = "cycle draft_step scatter target accept write other".split()
    result = dict(zip(names, (statistics.mean(v) for v in zip(*selected)), strict=True))
    return (len(marks), len(out), count), result


def timing_span(events, start, stop, route):
    """Use draft start timestamps, retaining slow internal gaps and partial end cycles."""
    prefix = _ROUTES[route][0]
    marks = [ts for ts, _, name in events if name.startswith(prefix) and start <= ts < stop]
    if len(marks) < 2 or any(b <= a for a, b in zip(marks, marks[1:])):
        raise ValueError("Expected increasing draft starts inside the sample")
    gaps = [b - a for a, b in zip(marks, marks[1:])]
    return {
        "before_first": (marks[0] - start) / 1e6,
        "first_to_last": (marks[-1] - marks[0]) / 1e6,
        "after_last": (stop - marks[-1]) / 1e6,
        "longest_gap": max(gaps) / 1e6,
        "gaps_ge_50ms": sum(dt for dt in gaps if dt >= 50_000) / 1e6,
    }


def summarize(trace, window, route="standard"):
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
               if any(name.startswith(_ROUTES[route][-2]) for _, _, name in v)]
    if len(decoder) != 8:
        raise ValueError("Expected a single TP8 decode worker")
    aliases = _ROUTES[route][-2]
    if isinstance(aliases, tuple):
        found = {prefix for row in decoder for _, _, label in row
                 for prefix in aliases if label.startswith(prefix)}
        if len(found) != 1:
            raise ValueError("Ambiguous sampled verifier revision")
    counts, times = zip(*(measure(items, start, stop, route) for items in decoder))
    for col in zip(*counts):
        if max(col) - min(col) > 2:
            raise ValueError("Rank counts differ, inspect the trace")
    us = {k: round(statistics.mean(x[k] for x in times), 2) for k in times[0]}
    per_rank = [timing_span(items, start, stop, route) for items in decoder]
    span = {k: round(statistics.median(x[k] for x in per_rank), 6) for k in per_rank[0]}
    return {"selection_complete_dominant_per_rank": counts[0], "mean_us": us,
            "draft_start_median_s": span}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("score", type=Path)
    ap.add_argument("windows", type=Path)
    ap.add_argument("trace", type=Path)
    ap.add_argument("--proposals", type=int, choices=[3, 7], required=True)
    ap.add_argument("--route", choices=tuple(_ROUTES), default="standard")
    ap.add_argument("--decode-config", type=Path)
    args = ap.parse_args()
    if args.route != "standard" and args.decode_config is None:
        ap.error("The selected route requires --decode-config")
    if args.decode_config is not None:
        check_config(json.loads(args.decode_config.read_bytes()), args.proposals, args.route)
    event = json.loads(args.score.read_text())
    is_block = args.route in ("block", "block-step")
    golden = {3: 3.10, 7: 4.18} if is_block else {3: 3.06, 7: 4.05}
    check = acceptance(event, args.proposals, golden[args.proposals])
    std = event["results"]["block" if is_block else "standard"]
    if (check["ratio"] != std["ratio"] or check["al"] != std["acceptance_length"]
            or check["in_band"] != (std["status"] == "pass")):
        raise ValueError("Acceptance disagrees with replay client")
    print(json.dumps(check))
    print(json.dumps(summarize(args.trace, json.loads(args.windows.read_text()), args.route)))


if __name__ == "__main__":
    main()
