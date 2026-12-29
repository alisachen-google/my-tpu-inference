"""Match comparable turns across both PP hours and the AGG headline client.

Run where best.r28 is the AGG headline client export. Treat warmup as
history only. Per-conversation resampling is a sensitivity check conditional
on the observed pairs. It does not estimate variance across repeated runs.
"""

from collections import defaultdict
import csv, sys
from statistics import fmean
import numpy as np
from paired_recency import history, band
from target_mix import p90


def resample(group):
    by_session = defaultdict(list)
    for key, a, b in group:
        by_session[key[0]].append(a.new - b.new)
    counts = np.array([len(v) for v in by_session.values()])
    sums = np.array([sum(v) for v in by_session.values()])
    rng = np.random.default_rng(290030)
    z = []
    for _ in range(40):
        ix = rng.integers(0, len(counts), size=(125, len(counts)))
        z.extend(sums[ix].sum(axis=1) / counts[ix].sum(axis=1))
    return len(counts), *np.quantile(z, [0.025, 0.975])


def pair(name, ref, prior):
    pp, history_pp = history(name + ".r28")
    groups = defaultdict(list)
    for k in sorted(pp.keys() & ref.keys(), key=repr):
        a, b = pp[k], ref[k]
        if a.output != b.output:
            continue
        for label in [120, 60, 180, 300]:
            g = band(history_pp.get(k), prior.get(k), label)
            if label != 120 and g not in ("both older", "both recent"):
                continue
            for tol in [None, 16]:
                if tol is not None and abs(a.prompt - b.prompt) > tol:
                    continue
                groups[g, label, tol].append((k, a, b))
                if label == 120:
                    groups["all", label, tol].append((k, a, b))
    for (g, cut, tol), vals in sorted(groups.items(), key=lambda r: repr(r[0])):
        if not vals:
            continue
        diffs = [a.new - b.new for _, a, b in vals]
        measurable = [(a, b) for _, a, b in vals if min(a.rate, b.rate) > 0]
        l, r = zip(*measurable) if len(measurable) > 1 else ([], [])
        n, lo, hi = resample(vals)
        _, x, y = zip(*vals)
        d = {
            "profile": name,
            "threshold_s": cut,
            "band": g,
            "max_input_difference": tol if tol is not None else "any",
            "n": len(vals),
            "conversations": n,
            "total_delta": sum(diffs),
            "mean_delta": fmean(diffs),
            "mean_low": lo,
            "mean_high": hi,
            "new_pp": fmean(t.new for t in x),
            "new_agg": fmean(t.new for t in y),
            "more_64k_pp": sum(t.new > 65536 for t in x),
            "more_64k_agg": sum(t.new > 65536 for t in y),
            "higher_pp_by_64k": sum(i > 65536 for i in diffs),
            "higher_agg_by_64k": sum(i < -65536 for i in diffs),
            "ttft_pp_s": fmean(t.ttft for t in x),
            "ttft_agg_s": fmean(t.ttft for t in y),
            "both_rated": len(measurable),
            "p90_pp": p90(l) if l else None,
            "p90_agg": p90(r) if r else None,
        }
        if tol == 16 and (
            g == "both older" or cut == 120 and g in ["both recent", "all"]
        ):
            print(
                name,
                g,
                cut,
                len(vals),
                n,
                sum(diffs),
                round(fmean(diffs)),
                round(lo),
                round(hi),
                d["higher_pp_by_64k"],
                d["higher_agg_by_64k"],
            )
        yield {k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()}


if __name__ == "__main__":
    ref, prior = history("best.r28")
    assert len(ref) == 4556
    data = [item for n in ("f28-pp80-1", "f29-pp80-1") for item in pair(n, ref, prior)]
    with open(sys.argv[1], "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
