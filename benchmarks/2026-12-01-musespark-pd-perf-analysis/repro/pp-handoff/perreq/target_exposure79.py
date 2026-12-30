"""Partition stable TP8 decode time by the number of live request rows.

One-hour q8 runs only. Only the visible, aligned part of the target duration
inside each client stream is shortened. Missing durations, re-batching, host
delay and the observed cost denominator are kept fixed. The hypothetical
reductions apply to the WHOLE target, not the expert block in isolation.
"""

from pathlib import Path
from collections import Counter
import argparse
import json
import numpy as np
from cost_curve30 import read as read_csv, linear, TPU, GPU
from phase_tail30 import cumulative
from stream_visibility68 import read, p90


def partition(rows, cyc, all_rates):
    missing = Counter(v for v in all_rates if v > 0)
    missing.subtract(rows[rows[:, 13] > 0, 13])
    if any(v < 0 for v in missing.values()):
        raise ValueError("cycle join contains an unrecorded stream")
    if not np.all(np.isin(cyc[:, 0], (0, 1))) or not np.all(
        np.isin(cyc[:, 2], np.arange(1, 6))
    ):
        raise ValueError("expected two workers with at most five requests each")
    active = []
    for d in (0, 1):
        cycles = cyc[cyc[:, 0] == d]
        start = np.rint(cycles[:, 1] * 1e6)
        end = start + np.rint(cycles[:, 5] * 1e3)
        if np.any(end <= start) or np.any(start[1:] < end[:-1]):
            raise ValueError("overlapping or empty target intervals")
        r = rows[(rows[:, 3] == d) & (rows[:, 13] > 0)]
        rate = r[:, 13]
        seconds = (r[:, 12] - 1) / rate
        begin = r[:, 1]
        finish = begin + seconds
        good = (seconds > 0) & (np.abs(finish - r[:, 2]) < 0.01)
        missing.update(rate[~good])
        edges = np.stack([begin[good], finish[good]]) * 1e6
        fractions = []
        for count in range(1, 6):
            sel = cycles[:, 2] == count
            lo, hi = cumulative(start[sel], end[sel], edges)
            fractions.append((hi - lo) / (seconds[good] * 1e6))
        active.append(np.column_stack([rate[good], *fractions]))
    missing_rates = list(missing.elements())
    if missing_rates:
        active.append(
            np.column_stack([missing_rates, np.zeros((len(missing_rates), 5))])
        )
    parts = np.vstack(active)
    if not np.array_equal(
        np.sort(parts[:, 0]), np.sort([v for v in all_rates if v > 0])
    ):
        raise ValueError("client rate multiset changed")
    if not np.all(parts[:, 1:] >= -1e-9) or not np.all(
        parts[:, 1:].sum(axis=1) <= 1 + 1e-6
    ):
        raise ValueError("impossible exposure")
    return parts, len(missing_rates)


def evaluate(rate, share, parity):
    def score(fraction):
        return p90(rate / (1 - fraction * share))

    result = {f"cut{x}": round(score(x / 100), 4) for x in (0, 1, 2, 5, 10)}
    if parity <= score(0):
        result["cut_pct_to_parity"] = 0.0
    elif score(0.95) < parity:
        result["cut_pct_to_parity"] = None
    else:
        lo, hi = 0.0, 0.95
        for _ in range(25):
            mid = (lo + hi) * 0.5
            if score(mid) < parity:
                lo = mid
            else:
                hi = mid
        result["cut_pct_to_parity"] = round(hi * 100, 4)
    return result


def report(r, cyc, rates, vr, point):
    parts, unmatched = partition(r, cyc, rates)
    client = parts[:, 0]
    measured = p90(client)
    if abs(measured - float(point["p90"])) > 1e-4:
        raise ValueError("baseline disagrees with client score")
    x, y = zip(
        *sorted((float(a["p90"]), float(a["tokens_per_gpu"]) * TPU / GPU) for a in vr)
    )
    if not all(a > b > 0 for a, b in zip(y, y[1:])):
        raise ValueError("reference not monotonic")
    if int(point["active"]) != int(point["reserved"]):
        raise ValueError("restrict this comparison to fully utilized allocations")
    t = float(point["tokens_per_active_chip"])
    parity = linear(y[::-1], x[::-1], t)
    tail = client < measured
    stats = dict(
        job=point["job"],
        rate=round(measured, 4),
        cc=int(point["cc"]),
        chip=round(t, 2),
        stable=len(cyc),
        clients=len(client),
        tail=int(tail.sum()),
        unmatched=unmatched,
        parity=round(parity, 4),
        need_at_400=round(linear(x, y, 400), 2),
    )
    stats["target_pct"] = [
        round(100 * cyc[cyc[:, 2] == c, 5].sum() / cyc[:, 5].sum(), 3)
        for c in range(1, 6)
    ]
    stats["tail_mean_pct"] = [
        round(100 * parts[tail, c].mean(), 3) for c in range(1, 6)
    ]
    for label, cols in (
        ("small", slice(1, 4)),
        ("three", slice(3, 4)),
        ("large", slice(4, 6)),
        ("all", slice(1, 6)),
    ):
        share = parts[:, cols].sum(axis=1)
        stats[label] = evaluate(client, share, parity)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("job")
    p.add_argument("--notes", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--clock", type=Path, required=True)
    args = p.parse_args()
    vr = read_csv(args.notes / "VR200_DEC19.csv")
    (point,) = [
        x
        for x in read_csv(args.notes / "PP8_PD_COST_DEC30.csv")
        if x["job"] == args.job
    ]
    rates = [x[2] for x in read(Path("perreq", args.name + ".jsonl"))]
    with np.load(args.clock / (args.name + ".69.npz")) as z:
        cyc = np.load(args.cache / (args.name + ".stable.npy"))
        print(json.dumps(report(z["rows"], cyc, rates, vr, point)))
