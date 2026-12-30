"""Translate localized overlap into a sensitivity check on the full P90.

This deliberately changes time in observed, stable steps only. Keep every
other positive rate fixed. Do not use these values as measured performance.
No adjustments are made for re-batching, correlated stalls or scheduling
feedback. Checkpoints are temporal proxies, not measured transfer endpoints.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
from arrival_pair69 import eligible
from phase_tail30 import cumulative
from stream_visibility68 import p90, read


def counted(centres, markers, left, right):
    """Count half-open windows without assigning a cycle to two transfers."""
    if left >= right:
        raise ValueError("bad window")
    m = np.sort(markers)
    return np.searchsorted(m + left, centres, "right") - np.searchsorted(
        m + right, centres, "right"
    )


def project(r, cyc, checkpoints, all_rates, left=-0.95, right=-0.45, ms=0.98):
    if ms <= 0 or ms >= 3:
        raise ValueError("expected a small step reduction")
    cutoff = p90(np.asarray(all_rates))
    missing = Counter(v for v in all_rates if v > 0)
    missing.subtract(r[r[:, 13] > 0, 13])
    if any(x < 0 for x in missing.values()):
        raise ValueError("unmatched client rate")
    adjusted = []
    windows = eligible(r, checkpoints) & (r[:, 10] >= 512)
    counts = Counter()
    for d in (0, 1):
        subset = cyc[cyc[:, 0] == d]
        start = np.rint(subset[:, 1] * 1e6)
        delta = np.rint(subset[:, 4] * 1e3)
        end = start + delta
        mid = (start + end) * 0.5e-6
        m = r[windows & (r[:, 3] == d), 4]
        hits = counted(mid, m, left, right)
        use = hits > 0
        counts["events"] += len(m)
        counts["steps"] += len(subset)
        counts["affected"] += int(use.sum())
        counts["overlapping"] += int((hits > 1).sum())
        counts["stable_us"] += int(delta.sum())
        counts["affected_us"] += int(delta[use].sum())
        if np.any(start[1:] < end[:-1]) or np.any(delta <= 0):
            raise ValueError("bad cycles")
        rows = r[(r[:, 3] == d) & (r[:, 13] > 0)]
        begin = rows[:, 1]
        rate = rows[:, 13]
        seconds = (rows[:, 12] - 1) / rate
        finish = begin + seconds
        good = (seconds > 0) & (np.abs(finish - rows[:, 2]) < 0.01)
        if not np.all(good):
            missing.update(rate[~good])
            counts["unmatched_clock"] += int((~good).sum())
            begin, finish, seconds, rate = (
                begin[good],
                finish[good],
                seconds[good],
                rate[good],
            )
        edges = np.stack([begin, finish]) * 1e6
        # Count time saved only in the covered parts of these intervals.
        # A single step can be shared by multiple active streams.
        saved = np.minimum(ms * 1e3, 0.5 * delta[use])
        counts["removed_us"] += int(saved.sum())
        amount = np.diff(cumulative(end[use] - saved, end[use], edges), axis=0)[0]
        share = amount / (1e6 * seconds)
        if np.any(share >= 1) or np.any(share < 0):
            raise ValueError("invalid overlap")
        slow = rate < cutoff
        counts["touched"] += int((share > 0).sum())
        counts["touched_tail"] += int(((share > 0) & slow).sum())
        counts["matched_tail"] += int(slow.sum())
        adjusted.append((rate, share))
    untouched = list(missing.elements())
    counts["all_tail"] = sum(0 < v < cutoff for v in all_rates)
    out = {}
    for factor in (0, 0.25, 1):
        test = np.concatenate([*(v / (1 - factor * s) for v, s in adjusted), untouched])
        result = p90(test)
        if not factor and abs(result - cutoff) > 1e-6:
            raise ValueError("score drift")
        out[str(factor)] = round(result, 4)
    return dict(**counts, unassigned=len(untouched), p90=out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--clock", type=Path, required=True)
    cli.add_argument("names", nargs="+")
    args = cli.parse_args()
    for name in args.names:
        rates = [x[2] for x in read(Path("perreq", name + ".jsonl"))]
        with np.load(args.clock / (name + ".69.npz")) as z:
            cyc = np.load(args.cache / (name + ".stable.npy"))
            for label, left, right, ms in [
                ("core", -0.95, -0.45, 0.98),
                ("extended", -1.4, -0.4, 0.908),
            ]:
                print(
                    label,
                    name,
                    json.dumps(
                        project(z["rows"], cyc, z["releases"], rates, left, right, ms)
                    ),
                    flush=True,
                )
