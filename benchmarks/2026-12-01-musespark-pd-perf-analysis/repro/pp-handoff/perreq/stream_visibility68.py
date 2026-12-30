"""Summarize client-side receiver timing. Private exports in, counts only out.

The P90 is reciprocal p90 ITL for measured positive rates. Replacements are
mathematical bounds for the affected group, not corrected benchmark scores.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import orjson


def read(path):
    with path.open("rb") as f:
        for line in f:
            row = orjson.loads(line)
            meta = row["metadata"]
            if meta.get("benchmark_phase") != "profiling" or meta.get("was_cancelled"):
                continue
            d = row["metrics"]

            def metric(key, unit, optional=False):
                if optional and key not in d:
                    return 0
                field = d[key]
                if field["unit"] != unit:
                    raise ValueError(f"unexpected unit for {key}")
                return field["value"]

            yield (
                metric("output_sequence_length", "tokens"),
                metric("decode_duration", "ms"),
                metric("output_token_throughput_per_user", "tokens/sec/user", True),
                metric(
                    "full_response_output_token_throughput_per_user",
                    "tokens/sec/user",
                    True,
                ),
                d["http_req_chunks_received"]["value"],
                metric("full_decode_duration", "ms"),
            )


def p90(rates):
    positive = rates[rates > 0]
    if len(positive) == 0:
        raise ValueError("no measurements")
    return float(1000 / np.percentile(1000 / positive, 90))


def audit(data, min_len=100, ms=5):
    x = np.asarray(data, dtype=float)
    if not np.isfinite(x).all() or np.any(x < 0) or ms <= 0 or min_len < 2:
        raise ValueError("invalid metric or bound")
    length, span, rate, full, chunks, duration = x.T
    valid = rate > 0
    group = (length >= min_len) & (span < ms)
    keep = valid & ~group
    size = int(group.sum())
    if not keep.any():
        raise ValueError("no observed rates outside the short group")
    # Extremes for the whole group are represented by points outside
    # the empirical support, only valid if both p90 ranks remain interior.
    total = size + int(keep.sum())
    if size >= (total - 1) * 0.1:
        raise ValueError("group too large for a finite lower bound")
    bounds = [
        p90(np.r_[rate[keep], np.full(size, z)])
        for z in (rate[keep].min() / 2, rate[keep].max() * 2)
    ]
    return dict(
        requests=len(rate),
        positive=int(valid.sum()),
        length_eligible=int((length >= min_len).sum()),
        short=size,
        short_positive=int((valid & group).sum()),
        short_one_chunk=int((group & (chunks <= 1)).sum()),
        short_full=int((group & (duration < ms)).sum()),
        p90=round(p90(rate), 5),
        p90_without_short=round(p90(rate[keep]), 5),
        p90_full=round(p90(full), 5),
        all_short_assigned_extremes=[round(x, 5) for x in bounds],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("export", nargs="+", type=Path)
    cli.add_argument("--min-len", type=int, default=100)
    cli.add_argument("--ms", type=float, default=5)
    args = cli.parse_args()
    for n, path in enumerate(args.export):
        print(n, json.dumps(audit(list(read(path)), args.min_len, args.ms)))
