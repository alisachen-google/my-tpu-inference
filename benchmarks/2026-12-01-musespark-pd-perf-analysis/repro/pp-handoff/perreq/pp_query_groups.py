"""Estimate the reach of a partial-query change using inferred PP0 row shapes.

Lengths are assigned without looking at durations. No speed is inferred from
counts. The per-bucket model and slope come from the corresponding startup log.
"""

import argparse
import csv
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from rowfit29 import inputs, model, solve, validate_repeats
from pp_ratio_budget import seconds


def recover(base, log):
    ladder, slope = model(log)
    x, starts, short, probes = inputs(base, log)
    # A client checkpoint and the initial batch may be several passes apart
    # even without crossing a prefix insertion stride. Don't assign an exact
    # one-pass deadline. Also test the pending-token bound independently.
    bounded = solve(x, starts, short, probes, 20, 72, 0, True)
    relaxed = solve(x, starts, short, probes, 24, 96, 0, False)
    assert len(bounded) == len(relaxed) == len(x)
    for i in range(len(x)):
        assert bounded[i] <= relaxed[i]
    validate_repeats(base, x, relaxed)
    rows = []
    for i, options in relaxed.items():
        shapes = {tuple(sorted((p, t) for p, t, _ in batch)) for batch in options}
        if len(shapes) != 1:
            continue
        shape = next(iter(shapes))
        assert len(shape) == x[i, 1] and sum(t for _, t in shape) == x[i, 2]
        rows.extend((i, p, t) for p, t in shape)
    return x, np.asarray(sorted(rows)), np.asarray(ladder), slope


def blocks(prefix, work):
    """Count Q×K elements before and after changing only unmasked KV blocks."""
    p, w = np.broadcast_arrays(
        np.asarray(prefix, dtype=np.int64), np.asarray(work, dtype=np.int64)
    )
    if np.any(p < 0) or np.any(w <= 0):
        raise ValueError("Need nonnegative prefix, positive query length")
    b = 1024
    earlier = (w - 1) // b
    tail = w - earlier * b
    # All preceding query blocks are full. Include the diagonal K blocks.
    prior = earlier * ((p + b - 1) // b) * b**2 + earlier * (earlier + 1) // 2 * b**2
    total = (p + w + b - 1) // b
    # Last key <= the first query of the last Q block.
    clear = (p + earlier * b + 1) // b
    assert np.all((clear >= 0) & (clear <= total))
    parent = np.where(tail <= 512, (tail + 255) // 256 * 256, b)
    candidate = (tail + 127) // 128 * 128
    before = prior + total * parent * b
    delta = clear * (parent - candidate) * b
    assert np.all((delta >= 0) & (delta < before))
    logical = w * (p + w / 2)
    return logical, before, delta, clear, tail


def features(x, rows, ladder, slope):
    i, p, w = rows.T

    def pool(weights):
        return np.bincount(i, weights=weights, minlength=len(x))

    mask = pool(w) > 0
    assert np.array_equal(pool(w)[mask], x[mask, 2])
    assert np.array_equal(x[:, 9], np.ceil(x[:, 2] / 1024) * 1024)
    logical, before, delta, clear, tail = blocks(p, w)
    fixed = ladder[x[:, 9].astype(int) // 1024 - 1]
    return dict(
        valid=mask,
        time=x[:, 10],
        original=fixed + slope * pool(logical),
        grouped=fixed + slope * pool(before),
        pairs=pool(before),
        removed=pool(delta),
        saved_ms=slope * pool(delta),
        changed_rows=pool(delta > 0),
        newly_partial=pool((clear > 0) & (tail > 512) & (tail <= 896)),
        above_half=pool(delta * (tail > 512)),
        queries=pool(w),
        prefix_sum=pool(p * w),
        short=pool(w <= 1024),
        tile_qk=pool(clear * 1024**2),
    )


def summary(name, src, x, first, stop, factor):
    pos = ((x[:, 0] - first) // 60).astype(int)
    full = pos < (stop - first) // 60
    high = np.bincount(pos, weights=src["time"] / 1000)[pos] * factor > 60.0
    for label, group in (
        ("all", pos >= 0),
        ("high", high & full),
        ("other", ~high & full),
    ):
        ok = src["valid"] & group

        def total(key):
            return src[key][ok].sum()

        actual = src["time"][ok]
        err1 = np.abs(actual - src["original"][ok])
        err2 = np.abs(actual - src["grouped"][ok])
        row_count = int(x[ok, 1].sum())
        yield dict(
            run=name,
            group=label,
            steps=int(group.sum()),
            resolved=int(ok.sum()),
            rows=row_count,
            affected=int(total("changed_rows")),
            newly_partial=int(total("newly_partial")),
            affected_steps=int((src["removed"][ok] > 0).sum()),
            measured_s=actual.sum() / 1000,
            measured_us_per_token=1000 * actual.sum() / total("queries"),
            mean_prefix_per_query=total("prefix_sum") / total("queries"),
            original_s=total("original") / 1000,
            grouped_s=total("grouped") / 1000,
            original_mae=err1.mean(),
            grouped_mae=err2.mean(),
            original_p95=np.percentile(err1, 95),
            grouped_p95=np.percentile(err2, 95),
            original_over300=int((src["original"][ok] > 300).sum()),
            grouped_over300=int((src["grouped"][ok] > 300).sum()),
            real_over300=int((actual > 300).sum()),
            elements_removed=int(total("removed")),
            fraction_of_padded=total("removed") / total("pairs"),
            fraction_from_above_half=total("above_half") / total("removed")
            if total("removed")
            else 0,
            slope_sensitivity_s=total("saved_ms") / 1000,
            slope_sensitivity=total("saved_ms") / actual.sum(),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("budget", type=Path)
    p.add_argument("parsed", type=Path)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    with args.budget.open() as f:
        factors = {
            r["run"]: float(r["total_required"])
            for r in csv.DictReader(f)
            if r["proposed_d"] == "3"
        }
    rows = []
    for n in args.names:
        with redirect_stdout(sys.stderr):
            x, lens, ladder, slope = recover(
                str(args.parsed / n), Path("stall", n + ".prefill.gz")
            )
        first, stop = map(
            seconds, Path("stall", n + ".collect.txt").read_text().split()[2:5:2]
        )
        rows.extend(
            summary(n, features(x, lens, ladder, slope), x, first, stop, factors[n])
        )
    out = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    out.writeheader()
    out.writerows(
        {
            k: (round(float(v), 7) if isinstance(v, (float, np.floating)) else v)
            for k, v in r.items()
        }
        for r in rows
    )


if __name__ == "__main__":
    main()
