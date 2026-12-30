"""Estimate the context-sensitive part of a verified decode step.

Use disjoint same-worker/program interval pairs from context_cost30. Attribute
only the fitted increment above a common short history. Charge fractions of
steps at the edges of each client stream, without stretching the uncovered
part. The rest includes short-history attention and all non-attention work.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from context_cost30 import candidates
from target_exposure79 import partition
from stream_visibility68 import read, p90


def integral(start, end, density, at):
    """Weighted length of nonoverlapping half-open intervals up to each edge."""
    if not (len(start) == len(end) == len(density)):
        raise ValueError("lengths differ")
    if np.any(start[1:] < end[:-1]) or np.any(end <= start):
        raise ValueError("overlap or empty step")
    if not np.all((density >= 0) & (density <= 1)):
        raise ValueError("invalid fraction")
    i = np.searchsorted(end, at, side="right")
    prefix = np.r_[0, np.cumsum((end - start) * density)]
    return prefix[i] + np.r_[density, 0][i] * np.maximum(
        at - np.r_[start, np.inf][i], 0
    )


def projected(rows, cyc, count, slope, pivot):
    if slope < 0 or pivot < 0:
        raise ValueError("invalid fit")
    alive = cyc[:, 2] == count
    weight = slope * np.maximum(cyc[:, 3] - pivot, 0) / (1e5 * cyc[:, 5]) * alive
    # A few profiler spans are shorter than the fitted increment. Keep that
    # time in the denominator but do not assign them any potential savings.
    weight[weight >= 1.0] = 0.0
    blocks = []
    for d in (0, 1):
        m = cyc[:, 0] == d
        c = cyc[m]
        start = np.rint(c[:, 1] * 1e6)
        end = start + np.rint(c[:, 5] * 1e3)
        r = rows[(rows[:, 3] == d) & (rows[:, 13] > 0)]
        seconds = (r[:, 12] - 1) / r[:, 13]
        begin = r[:, 1]
        finish = begin + seconds
        valid = (seconds > 0) & (np.abs(finish - r[:, 2]) < 0.01)
        edges = np.stack((begin[valid], finish[valid])) * 1e6
        a, b = integral(start, end, weight[m], edges)
        blocks.append(np.column_stack([r[valid, 13], (b - a) / (1e6 * seconds[valid])]))
    return np.vstack(blocks)


def fit(cyc, count, shift, tol=16384, window=180):
    pairs = list(candidates(cyc, count, window, shift, tol))
    if len(pairs) < 30:
        raise ValueError("too few paired intervals")
    a, b = np.asarray(pairs).transpose(1, 0, 2)
    delta = b - a
    slopes = delta[:, 5] * 1e5 / delta[:, 3]
    if not np.all(
        (delta[:, 0] == 0) & (delta[:, 2] == 0) & (np.abs(delta[:, 3] - shift) <= tol)
    ):
        raise ValueError("pair mismatch")
    return dict(
        n=len(a),
        positive_pct=round(100 * np.mean(slopes > 0), 2),
        slope=float(np.median(slopes)),
        workers=[round(float(np.median(slopes[a[:, 0] == d])), 4) for d in (0, 1)],
        median_gap_s=round(float(np.median(abs(delta[:, 1]))), 2),
        median_deltas=np.median(delta[:, 3:8], axis=0).round(4).tolist(),
    )


def analyze(rows, cyc, rates, pivot=131072):
    parts, missing = partition(rows, cyc, rates)
    count = int(
        1 + np.argmax(np.bincount(cyc[:, 2].astype(int), weights=cyc[:, 5])[1:])
    )
    paired = {k: fit(cyc, count, k) for k in (131072, 262144, 524288)}
    slope = paired[262144]["slope"]
    client = parts[:, 0]
    measured = p90(client)
    tail = client < measured
    fitted = projected(rows, cyc, count, slope, pivot)
    if not np.array_equal(client[: len(fitted)], fitted[:, 0]) or len(
        fitted
    ) + missing != len(client):
        raise ValueError("client join changed")
    share = np.r_[fitted[:, 1], np.zeros(missing)]
    if np.any(share < -1e-7) or np.any(share > parts[:, count] + 1e-7):
        raise ValueError("exposure outside target")
    selected = cyc[cyc[:, 2] == count]
    fitted_ms = slope * np.maximum(0, selected[:, 3] - pivot) / 1e5
    skipped = fitted_ms >= selected[:, 5]
    fitted_ms[skipped] = 0.0
    return dict(
        count=count,
        skipped=int(skipped.sum()),
        stable=len(selected),
        measured=round(measured, 4),
        missing=missing,
        pivot=pivot,
        paired=paired,
        step_medians=np.median(selected[:, 3:8], axis=0).round(4).tolist(),
        increment_ms=np.percentile(fitted_ms, [10, 50, 90]).round(4).tolist(),
        increment_pct=round(100 * np.sum(fitted_ms) / np.sum(selected[:, 5]), 3),
        tail_pct=round(100 * share[tail].mean(), 3),
        tail_target_pct=round(100 * parts[tail, count].mean(), 3),
        score_if_shorter={
            pc: round(p90(client / (1 - pc * share / 100)), 4)
            for pc in (0, 5, 10, 20, 50)
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--clock", type=Path, required=True)
    a = p.parse_args()
    rates = [x[2] for x in read(Path("perreq", a.name + ".jsonl"))]
    with np.load(a.clock / (a.name + ".69.npz")) as z:
        cyc = np.load(a.cache / (a.name + ".stable.npy"))
        print(json.dumps(analyze(z["rows"], cyc, rates)))
