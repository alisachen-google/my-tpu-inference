"""Independent D check, plus target, draft and residual time by row count."""

import csv
import sys
from pathlib import Path

import numpy as np

from pp_serve_clock import fit, load, work
from pp_serve_events import run


def validate(clients, cycles, n):
    x, w, p, clip = load(clients, cycles, n)
    a = np.load(cycles / (n + ".stable.npy"), mmap_mode="r")
    o = run(x, w, p, x[:, 0], max(p))
    error = np.max(np.abs(np.array(o[:2]) - x[:, 3:5].T))
    assert error < 1e-6
    cycle = []
    approx = np.zeros(len(x))
    for d in (0, 1):
        learn = fit(a[a[:, 0] != d])
        hold = a[a[:, 0] == d]
        for k in sorted(learn):
            b = hold[hold[:, 2] == k]
            y = np.interp(b[:, 3], *learn[k][:2]) * 1000
            cycle.extend(abs(y - b[:, 4]) / b[:, 4])
        # Fit one overhead factor from the other D's completion intervals.
        sel = x[:, 0] != d
        v = x[sel]
        inferred = work(v[:, 3], v[:, 4], v[:, 5], learn)[0]
        valid = (v[:, 9] > 1) & (inferred > 0)
        factor = inferred[valid].sum() / (v[valid, 9] - 1).sum()
        client = x[~sel]
        z = np.maximum(0, client[:, 9] - 1) * factor
        # No generation work is inferred from the held-out end or rate.
        # Recorded first-token timestamps are still used, including stalls.
        r = run(client, z, learn, np.zeros(len(z), int), max(p))
        approx[~sel] = r[1] - r[0]
    mask = x[:, 8] > 0
    assert np.all(approx[mask] > 0)
    orig = x[mask, 4] - x[mask, 3]
    y = x[mask, 8]
    proj = y * orig / approx[mask]
    bias = (approx[mask] - orig) / orig
    keep = orig >= 0.5
    return dict(
        run=n,
        timed=len(x),
        nonzero=sum(mask),
        tiny=sum(w == 0),
        cycles=len(a),
        cap=max(p),
        clip_busy_pct=clip * 100,
        max_error_us=1e6 * error,
        cycle_mape50=100 * np.median(cycle),
        cycle_mape90=100 * np.quantile(cycle, 0.9),
        span_bias_pct=100 * np.median(bias),
        span_mape50=100 * np.median(abs(bias)),
        span_mape90=100 * np.quantile(abs(bias), 0.9),
        span_long_mape90=100 * np.quantile(abs(bias[keep]), 0.9),
        obs_p90=np.quantile(y, 0.1),
        holdout_p90=np.quantile(proj, 0.1),
        holdout_output_p90=np.quantile(x[mask, 6] / approx[mask], 0.1),
    )


def pairs(cycles, n, width=32768, minimum=32):
    a = np.load(cycles / (n + ".stable.npy"), mmap_mode="r")
    assert np.max(abs(a[:, 4] - a[:, 5:8].sum(1))) < 1e-6
    keys = (a[:, 3] // width).astype(int)
    b = {}
    for d in (0, 1):
        for m in range(1, int(a[:, 2].max()) + 1):
            mask = (a[:, 0] == d) & (a[:, 2] == m)
            z = a[mask]
            k = keys[mask]
            for q in np.unique(k):
                t = z[k == q]
                if len(t) >= minimum:
                    # Means of components sum exactly, medians do not.
                    b[d, m, q] = len(t), t[:, 3:8].mean(0), np.median(t[:, 4:8], axis=0)
    for m in range(1, int(a[:, 2].max())):
        match = []
        for key, (sz, val, med) in b.items():
            d, r, q = key
            alt = b.get((d, r + 1, q))
            if r != m or alt is None:
                continue
            t, y, z = alt
            match.append((min(sz, t), *val, *(y - val), *(z - med)))
        assert match
        weights, v, *_ = np.array(match).T
        avg = np.average(np.array(match)[:, 1:], weights=weights, axis=0)
        yield dict(
            run=n,
            width=width,
            min_cycles=minimum,
            low=m,
            high=m + 1,
            groups=len(match),
            paired_mass=int(sum(weights)),
            context=avg[0],
            step=avg[1],
            target=avg[2],
            draft=avg[3],
            gap=avg[4],
            delta_context=avg[5],
            delta_step=avg[6],
            delta_target=avg[7],
            delta_draft=avg[8],
            delta_gap=avg[9],
            median_delta_step=avg[10],
            median_delta_target=avg[11],
            median_delta_draft=avg[12],
            median_delta_gap=avg[13],
        )


def emit(f, rows):
    writer = None
    for r in rows:
        if writer is None:
            writer = csv.DictWriter(f, fieldnames=list(r), lineterminator="\n")
            writer.writeheader()
        writer.writerow(
            {
                k: round(v, 7) if isinstance(v, (float, np.floating)) else v
                for k, v in r.items()
            }
        )


if __name__ == "__main__":
    clients, cycles, out = map(Path, sys.argv[1:4])
    names = sys.argv[4:]
    with (out / "validation.csv").open("w") as f:
        emit(f, (validate(clients, cycles, n) for n in names))
    with (out / "steps.csv").open("w") as f:
        emit(
            f,
            (
                r
                for n in names
                for w in [16384, 32768, 65536]
                for r in pairs(cycles, n, w)
            ),
        )
