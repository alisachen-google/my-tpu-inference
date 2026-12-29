"""Compare equal-output turns with the same preceding turn on each client.

Run on two original AgentX profile_export.jsonl files. Warmup is eligible
only as prior history. Use client timing for each correlation key, sorted by
start. Skip overlapping predecessors. No identifiers are printed. A common
predecessor does not guarantee that the prefix is reusable or was stored.
"""

import argparse
import json
from collections import defaultdict
from itertools import pairwise
from statistics import fmean

from target_mix import extract


def history(path):
    turns, _ = extract(path)
    sessions = defaultdict(list)
    with open(path) as src:
        for line in src:
            meta = json.loads(line)["metadata"]
            session = meta.get("x_correlation_id")
            if not session or meta.get("was_cancelled"):
                continue
            key = tuple(
                meta[k]
                for k in (
                    "conversation_id",
                    "turn_index",
                    "source_trace_id",
                    "source_outer_idx",
                    "agent_depth",
                )
            )
            sessions[session].append(
                (
                    meta["request_start_ns"],
                    meta["request_end_ns"],
                    key,
                    meta["benchmark_phase"],
                )
            )
    previous = {}
    for history in sessions.values():
        history.sort(key=lambda row: row[:2])
        for prior, current in pairwise(history):
            start, _, key, phase = current
            if phase == "profiling" and key in turns and start >= prior[1]:
                previous[key] = prior[2], (start - prior[1]) / 1e9
    return turns, previous


def band(left, right, seconds):
    if not left or not right:
        return "no paired predecessor"
    if left[0] != right[0]:
        return "different predecessor"
    recent = left[1] < seconds, right[1] < seconds
    if all(recent):
        return "both recent"
    return "split" if any(recent) else "both older"


def compare(left, right, seconds=120):
    a, prior_a = history(left)
    b, prior_b = history(right)
    groups = defaultdict(list)
    for key in a.keys() & b.keys():
        x, y = a[key], b[key]
        if x.output != y.output:
            continue
        pairs = x, y
        groups["all"].append(pairs)
        groups[band(prior_a.get(key), prior_b.get(key), seconds)].append(pairs)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("--seconds", type=float, default=120)
    args = parser.parse_args()
    if args.seconds < 0:
        parser.error("seconds must be nonnegative")
    groups = compare(args.left, args.right, args.seconds)
    print(
        "group | pairs | mean new L R | new >65536 L R | mean TTFT L R | sum new L-R | sum total L-R"
    )
    for group, pairs in sorted(groups.items()):
        a, b = zip(*pairs)
        print(
            group,
            len(pairs),
            *(round(fmean(t.new for t in rows), 1) for rows in (a, b)),
            *(sum(t.new > 65536 for t in rows) for rows in (a, b)),
            *(round(fmean(t.ttft for t in rows), 2) for rows in (a, b)),
            sum(t.new - u.new for t, u in pairs),
            sum(t.total - u.total for t, u in pairs),
            sep=" | ",
        )


if __name__ == "__main__":
    main()
