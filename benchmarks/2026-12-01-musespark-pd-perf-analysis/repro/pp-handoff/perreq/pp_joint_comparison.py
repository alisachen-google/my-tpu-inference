"""Compare co-located AgentX clients, preserving effective chip and D counts.

Run on archived, complete profiles only. Rates count successful completions.
The shared UTC intersection stops at the last scheduled send time, excluding
each drain. Also report identical elapsed spans as a start-time sensitivity.
Pair turns by source identity across *all* runs only for per-request metrics.
Never estimate throughput on the matched subset. Print no request identifiers.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from overlap118 import accounting
from target_mix import extract


def windows(bounds, trim):
    """Return per-client intervals with equal duration for each view."""
    if not bounds or trim < 0 or any(b <= a for a, b in bounds):
        raise ValueError("Invalid measurement bounds")
    left, right = max(a for a, b in bounds), min(b for a, b in bounds)
    if right <= left:
        raise ValueError("No shared interval")
    span = min(b - a for a, b in bounds)
    for label, intervals in (
        ("utc", [(left, right)] * len(bounds)),
        ("elapsed", [(a, a + span) for a, b in bounds]),
    ):
        for margin in sorted({0, trim}):
            if any(b - a <= 2 * margin for a, b in intervals):
                continue
            yield label, margin, [(a + margin, b - margin) for a, b in intervals]


def matched(turns, intervals):
    if len(turns) < 2 or len(turns) != len(intervals):
        raise ValueError("Need aligned runs and windows")
    common = set.intersection(
        *[
            {k for k, r in d.items() if r.start >= a and r.end <= b}
            for d, (a, b) in zip(turns, intervals, strict=True)
        ]
    )
    equal = [k for k in common if len({(d[k].prompt, d[k].output) for d in turns}) == 1]
    out = {}
    for scope, keys in (("common", common), ("equal_lengths", equal)):
        ok = [k for k in keys if all(d[k].rate > 0 for d in turns)]

        def metric(d):
            if not keys:
                return {}
            return dict(
                ttft=float(np.mean([d[k].ttft for k in keys])),
                rate10=float(np.percentile([d[k].rate for k in ok], 10))
                if ok
                else None,
                new=float(np.mean([d[k].new for k in keys])),
                prompt=float(np.mean([d[k].prompt for k in keys])),
                output=float(np.mean([d[k].output for k in keys])),
            )

        out[scope] = dict(n=len(keys), rate_n=len(ok), runs=[metric(d) for d in turns])
    return out


def compare(turns, decoders, bounds, trim=300):
    if len(turns) != len(decoders) or len(turns) != len(bounds) or min(decoders) < 1:
        raise ValueError("Inconsistent arms")
    labels = "completed total output rate10 ttft ttft90 prompt out_length streams_per_D token_per_stream total_per_output".split()
    for label, margin, spans in windows(bounds, trim):
        rows = []
        for d, nd, (a, b) in zip(turns, decoders, spans, strict=True):
            if not any(a < r.end <= b and r.rate > 0 for r in d.values()):
                raise ValueError("No measurable completion")
            row = accounting(d.values(), a, b, nd, 4 * (1 + nd))
            rows.append(dict(zip(labels, row.tolist(), strict=True)))
        yield dict(
            view=label,
            trim=margin,
            seconds=spans[0][1] - spans[0][0],
            intervals=[
                [datetime.fromtimestamp(x, timezone.utc).isoformat() for x in pair]
                for pair in spans
            ],
            rates=rows,
            **matched(turns, spans),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "arms", nargs="+", help="name:decode_count:UTC_start_isoformat_with_timezone"
    )
    p.add_argument("--duration", type=int, required=True)
    p.add_argument("--trim", type=int, default=300)
    args = p.parse_args()
    turns = []
    decoders = []
    bounds = []
    names = []
    for spec in args.arms:
        n, nd, ts = spec.split(":", 2)
        t = datetime.fromisoformat(ts)
        if t.tzinfo is None or n in names:
            raise ValueError("Missing timezone or duplicate profile")
        a = t.timestamp()
        d, omitted = extract(Path("perreq", n + ".jsonl"))
        meta = json.loads(Path("stall", n + ".digest.json").read_bytes())
        if not d or omitted or meta["output_error"] or meta["good"] != len(d):
            raise ValueError("Require complete successful export")
        start = min(r.start for r in d.values())
        end = max(r.end for r in d.values())
        nd = int(nd)
        rate = sum(r.total for r in d.values()) / (end - start) / (4 * (1 + nd))
        if (
            not -0.02 <= start - a < 5
            or end < a + args.duration - 2
            or abs(meta["tpc"] - rate) > 0.05
        ):
            raise ValueError("Start, duration or chip count mismatch")
        names.append(n)
        turns.append(d)
        decoders.append(nd)
        bounds.append((a, a + args.duration))
    for result in compare(turns, decoders, bounds, args.trim):
        print(json.dumps(dict(names=names, **result), allow_nan=False))


if __name__ == "__main__":
    main()
