"""Paired sensitivity to the mix of completion times in concurrent AgentX runs.

Use after confirming pool, build, recipe, chip counts, warmup and profile
health separately. Group requests by completion, retaining turns that started
before the common window. Partition the full overlap into equal blocks and
resample whole clock blocks together. Compute the 10th percentile of valid
stream rates anew for every draw. The percentile ranges describe variation
within these runs only. They cannot measure between-run variance, remove
differences in arrivals or routing, or establish a causal effect.
"""

import argparse
import datetime
import json
from pathlib import Path

import numpy as np

from matched_runs30 import boundaries, summary
from target_mix import extract


def quantiles(sorted_rates, group, counts):
    """Linear tenth percentiles for repeated blocks with integer weights."""
    if len(sorted_rates) == 0:
        raise ValueError("no valid rates")
    out = []
    for s in range(0, len(counts), 64):
        cdf = counts[s : s + 64, group].cumsum(axis=1)
        if np.any(cdf[:, -1] == 0):
            raise ValueError("draw without a valid rate")
        position = (cdf[:, -1] - 1) * 0.1
        lo = (cdf <= np.floor(position)[:, None]).sum(axis=1)
        hi = (cdf <= np.ceil(position)[:, None]).sum(axis=1)
        a, b = sorted_rates[lo], sorted_rates[hi]
        out.append(a + (b - a) * (position % 1))
    return np.concatenate(out)


def measure(rows, left, right, chips, counts):
    blocks = counts.shape[1]
    duration = right - left
    complete = [r for r in rows if left < r.end <= right]
    if not complete or chips <= 0 or not np.all(counts.sum(axis=1) == blocks):
        raise ValueError("invalid completion window, chip count or draws")
    edges = np.linspace(left, right, blocks + 1)
    group = np.searchsorted(edges, [r.end for r in complete], side="left") - 1
    if np.any(group < 0) or np.any(group >= blocks):
        raise ValueError("completion outside the window")
    valid = np.asarray([r.rate for r in complete])
    ordered = np.argsort(valid)
    ordered = ordered[valid[ordered] > 0]
    rates = quantiles(valid[ordered], group[ordered], counts)

    def total(values):
        return counts @ np.bincount(group, weights=values, minlength=blocks)

    n = total(np.ones(len(complete)))
    tokens = total([r.total for r in complete])
    output = total([r.output for r in complete])
    return {
        "total_per_chip": tokens / (chips * duration),
        "output_per_chip": output / (chips * duration),
        "p90": rates,
        "ttft_s": total([r.ttft for r in complete]) / n,
        "new_per_request": total([r.new for r in complete]) / n,
        "input_per_request": (tokens - output) / n,
        "output_per_request": output / n,
    }


def analyze(baseline, candidate, chips=12, seconds=120, trim=0, draws=2000, seed=84):
    if trim < 0 or seconds <= 0 or draws < 1:
        raise ValueError("invalid resampling settings")
    left, right = boundaries([baseline, candidate], False)[0]
    left, right = left + trim, right - trim
    blocks = int((right - left) / seconds)
    if blocks < 5:
        raise ValueError("need at least five paired time blocks")
    rng = np.random.default_rng(seed)
    counts = np.vstack(
        [
            np.ones(blocks, dtype=int),
            rng.multinomial(blocks, np.full(blocks, 1 / blocks), size=draws),
        ]
    )
    arms = []
    for rows in (baseline, candidate):
        data = measure(rows, left, right, chips, counts)
        # The first draw uses every block once, exactly as in matched_runs30.
        full = summary(rows, left, right, 1, chips)
        for key, index in (
            ("total_per_chip", 3),
            ("output_per_chip", 4),
            ("ttft_s", 5),
            ("p90", 6),
        ):
            np.testing.assert_allclose(data[key][0], full[index], rtol=1e-9)
        arms.append(data)
    a, b = arms
    pct = {}
    result = {}
    for key, ref in a.items():
        if np.any(ref <= 0):
            raise ValueError("undefined relative change for " + key)
        pct[key] = 100 * (b[key] / ref - 1)
        result[key] = {
            "baseline": ref[0],
            "candidate": b[key][0],
            "change_pct": pct[key][0],
            "sensitivity_pct": np.percentile(pct[key][1:], [2.5, 97.5]).tolist(),
        }
    return {
        "start_utc": datetime.datetime.fromtimestamp(
            left, datetime.timezone.utc
        ).isoformat(),
        "duration_s": right - left,
        "blocks": blocks,
        "seconds_per_block": (right - left) / blocks,
        "trim_s": trim,
        "draws": draws,
        "seed": seed,
        "chips": chips,
        "values": result,
        "fraction_both_up": float(
            np.mean((pct["p90"][1:] > 0) & (pct["total_per_chip"][1:] > 0))
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--chips", type=int, default=12)
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--trim", type=int, default=0)
    args = parser.parse_args()
    if args.base.samefile(args.candidate):
        parser.error("expected distinct files")
    runs = []
    for path in (args.base, args.candidate):
        rows, skipped = extract(path)
        if skipped or not rows:
            parser.error("incomplete requests")
        runs.append(list(rows.values()))
    result = analyze(*runs, chips=args.chips, seconds=args.seconds, trim=args.trim)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
