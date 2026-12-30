"""Upper bound on width-eight paired SWA in stable two/three-request batches.

Input: the local ten-column output of stable30.py --exclude-ambiguous
--save-local with 100 ms guards. Use only traces with a 2048-token SWA window,
512-token chunks, eight contiguous query positions, and 1..8 committed tokens
per active request per step. Calculations condition on the inferred stable
request sets staying live without replay, preemption, or retraction.

For contiguous q8 positions the exact four-chunk branch needs the initial
position to be a positive multiple of 512 at least 2048. In 64 consecutive
steps an active request can satisfy this once at most. Any two pairs in a set
of at most three requests share a request, even if reordered. Hence every
sliding window of 64 steps has at most one pair. Count the maximum separately
per run. To price the maximum exposure, credit an eligible step with its
ENTIRE target duration and solve weighted interval scheduling with gap 64.
This is a conditional ceiling on the arithmetic branch only. Changes to
prefetch order can affect every step. No individual positions are recorded.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def fast_four(position):
    """Mirror the kernel's SWA metadata for eight consecutive live positions."""
    if position < 0:
        raise ValueError("negative position")
    first = max(position - 2048 + 1, 0) // 512
    last = max(position - 1, 0) // 512
    count = last - first + 1 if position > 0 else 0
    first_clean = (max(position + 7 - 2048 + 1, 0) + 511) // 512
    lo = min(count, max(0, first_clean - first))
    hi = min(count, max(lo, position // 512 - first))
    return count == 4 and lo == 1 and hi == 4


def max_exposure(duration):
    """Maximize credited time subject to the sliding-window exclusion."""
    dp = [0.0]
    for index, cost in enumerate(duration):
        if not math.isfinite(cost) or cost < 0:
            raise ValueError("invalid target duration")
        dp.append(max(dp[-1], float(cost) + dp[max(0, index + 1 - 64)]))
    return dp[-1]


def bound(samples):
    if samples.ndim != 2 or samples.shape[1] != 10 or len(samples) == 0:
        raise ValueError("need ten stable30 columns")
    if not np.isfinite(samples).all() or (samples[:, 4:6] <= 0).any():
        raise ValueError("invalid step")
    if np.any(samples[:, 5] > samples[:, 4] + 1e-6):
        raise ValueError("target longer than cycle")
    for worker in np.unique(samples[:, 0]):
        times = samples[samples[:, 0] == worker, 1]
        if np.any(np.diff(times) <= 0):
            raise ValueError("duplicate or unordered starts")
    # Worker, live count, prompt sum, draft program, target program.
    keys = samples[:, [0, 2, 3, 8, 9]]
    short = (samples[:, 2] == 2) | (samples[:, 2] == 3)
    if not short.any():
        raise ValueError("no short batches")
    same = np.all(keys[1:] == keys[:-1], axis=1)
    # Cycle time is in ms, and time of day in seconds. Do not bridge a gap.
    gap = samples[1:, 1] - samples[:-1, 1] - samples[:-1, 4] / 1000
    continuation = same & (np.abs(gap) < 1e-7) & short[1:] & short[:-1]
    starts = np.flatnonzero(short & ~np.r_[False, continuation])
    stops = np.flatnonzero(short & ~np.r_[continuation, False]) + 1
    assert len(starts) == len(stops) and int((stops - starts).sum()) == short.sum()
    counts = ((stops - starts + 63) // 64).sum()
    upper_ms = sum(max_exposure(samples[i:j, 5]) for i, j in zip(starts, stops))
    all_ms = float(samples[:, 4].sum())
    return dict(
        stable=len(samples),
        short=int(short.sum()),
        runs=len(starts),
        max_hits=int(counts),
        max_short_pct=round(100 * counts / short.sum(), 5),
        max_all_pct=round(100 * counts / len(samples), 5),
        stable_seconds=round(all_ms / 1000, 5),
        max_target_seconds=round(upper_ms / 1000, 5),
        max_time_pct=round(100 * upper_ms / all_ms, 5),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arrays", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.arrays:
        print(path.name, json.dumps(bound(np.load(path, allow_pickle=False))))
