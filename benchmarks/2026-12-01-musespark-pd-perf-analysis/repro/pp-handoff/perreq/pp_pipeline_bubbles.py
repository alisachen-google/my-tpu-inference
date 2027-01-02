"""PP8 target concurrency and adjacent work, based on private aligned clocks.

Run with pp7_stage_times, pp_serve_pipeline and pp_credit_exposure on PYTHONPATH.
Only aggregate CSVs are emitted. Never infer a DMA stall from a host hit alone.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from pp7_stage_times import load
from pp_credit_exposure import events
from pp_prefill_demand import cover
from pp_ratio_budget import ORDER
from pp_serve_pipeline import pieces


def areas(start, stop, t):
    return cover(np.ravel(start), np.ravel(stop), t)


def histogram(name, v, x, valid, a):
    h, s, e, p = v.transpose(2, 0, 1)
    # Define an in-flight target by its PP0 entry and PP7 exit. Include edge
    # batches in occupancy, but trim 12 on both ends when selecting the clock.
    left, right = p[12, 0], e[-13, 0]
    boot = x[valid, 3]
    first, last = a[valid, :2].astype(int).T
    launch, final = h[first, 0], h[last, 0]
    assert np.all(boot <= launch + 1e-5)
    grid = np.unique(
        np.clip(np.r_[s.ravel(), e.ravel(), boot, launch, final], left, right)
    )
    dt = np.diff(grid)
    t = grid[:-1] + dt / 2
    depth = areas(s[:, 0], e[:, -1], t)
    running = areas(s, e, t)
    gap = areas(s[:, 0], e[:, 0], t) == 0
    assert (
        0 <= running.min()
        and running.max() <= 8
        and depth.max() <= 12
        and (running <= depth).all()
    )
    outstanding = areas(np.minimum(boot, launch), final, t)
    # No implication of eligibility. Bootstrap can precede host data readiness.
    rows = []
    for label, keep in [
        ("all", depth >= 0),
        ("0", depth == 0),
        ("1-7", (depth > 0) & (depth < 8)),
        ("8-11", (depth >= 8) & (depth < 12)),
        ("12", depth == 12),
    ]:

        def sec(m):
            return dt[keep & m].sum()

        weights = dt[keep]
        rows.append(
            dict(
                run=name,
                depth=label,
                seconds=weights.sum(),
                lt4_s=sec(depth < 4),
                lt2_s=sec(depth < 2),
                target_rank_s=weights @ running[keep],
                all8_s=sec(running == 8),
                pp0_gap_s=sec(gap),
                pp0_gap_unissued_s=sec(gap & (outstanding > 0)),
                pp0_gap_no_unissued_s=sec(gap & (outstanding == 0)),
                slot_deficit_s=weights @ np.maximum(8 - depth[keep], 0),
                rank_deficit_s=weights @ (np.minimum(depth[keep], 8) - running[keep]),
            )
        )
    assert abs(sum(i["seconds"] for i in rows[1:]) - (right - left)) < 1e-5
    return rows


def credits(name, v, boot, known, r):
    h, s, e, p = v.transpose(2, 0, 1)
    idx = np.arange(12, len(s) - 12)
    prev = p[idx, 0]
    due = np.maximum(prev, e[idx - 12, -1])
    released = np.maximum(due, boot[idx])
    issued = np.maximum(released, h[idx, 0])
    x = r["x"][idx]
    rows = []
    for label, keep in [
        ("all", np.ones(len(idx), dtype=bool)),
        ("unknown", ~known[idx]),
        ("known", known[idx]),
        ("host", known[idx] & (x[:, 4] > 0)),
        ("no_host", known[idx] & (x[:, 4] == 0)),
        ("host_128k", known[idx] & (x[:, 4] >= 131072)),
    ]:

        def span(z):
            return z[keep].sum()

        gap = span(s[idx, 0] - prev)
        full, offer = span(due - prev), span(released - due)
        submit, run = span(issued - released), span(s[idx, 0] - issued)
        assert abs(gap - full - offer - submit - run) < 1e-6 and run >= -1e-5
        rows.append(
            dict(
                run=name,
                type=label,
                count=keep.sum(),
                target_s=span(e[idx, 0] - s[idx, 0]),
                gap_s=gap,
                prior12_s=full,
                next_batch_floor_s=offer,
                after_floor_to_launch_s=submit,
                launch_to_start_s=run,
            )
        )
    return rows


def contexts(r):
    x = r["x"]
    i, p, w = r["rows"].astype(np.int64).T
    valid = np.bincount(i, minlength=len(x)) > 0
    assert (np.bincount(i, weights=w, minlength=len(x))[valid] == x[valid, 2]).all()
    # Weighted causal KV length, including the query token, in tokens.
    ctx = np.bincount(i, weights=w * (p + (w + 1) / 2), minlength=len(x)) / x[:, 2]
    ctx[~valid] = np.nan
    return ctx


def neighbors(name, v, r, a, mass):
    h, s, e, p = v.transpose(2, 0, 1)
    x = r["x"]
    ctx = contexts(r)
    dctx = np.diff(ctx, prepend=np.nan)
    delta = e[:, :-1] - p[:, 1:]
    inp, queue = np.maximum(delta, 0), np.maximum(-delta, 0)
    assert np.allclose(delta, inp - queue) and np.all((inp * queue) == 0)
    # Adjacent overlap amounts sum across downstream stages, not wall time.
    # For the same transition a positive and negative difference have opposite meanings.
    service = e - s
    g0 = s[:, 0] - p[:, 0]
    same_pad = x[:, 9] == np.roll(x[:, 9], 1)
    single = (x[:, 1] == 1) & (np.roll(x[:, 1], 1) == 1)
    strict = single & same_pad & (abs(np.diff(x[:, 2], prepend=0)) <= 256)
    known = np.isfinite(dctx)
    active = g0 <= 0.005
    # D slot-seconds allocated to the last chunk's wait for the previous
    # target on this device, from pp7_stage_work (edge definition).
    ok = mass["valid"]
    ix = a[ok, 1].astype(int)
    dwell = np.bincount(ix, weights=mass["busy"][ok], minlength=len(x))
    comp = np.bincount(ix, weights=mass["compute"][ok], minlength=len(x))
    rows = []
    for sample, base in [
        ("unconditional", np.arange(len(v)) > 0),
        ("known", known),
        ("same_pad", known & same_pad & active),
        ("close_q", known & strict & active),
        ("q1024", known & strict & active & (x[:, 9] == 1024)),
        (
            "q8192",
            known & strict & active & (x[:, 2] == 8192) & (np.roll(x[:, 2], 1) == 8192),
        ),
        ("different_pad", known & ~same_pad & active),
    ]:
        for label, mask in [
            ("all", base),
            ("near", base & (abs(dctx) < 32768)),
            ("far", base & (abs(dctx) >= 131072)),
            ("longer", base & (dctx >= 131072)),
            ("shorter", base & (dctx <= -131072)),
        ]:
            if not mask.any():
                continue
            step = service[mask].mean(1) - np.roll(service, 1, axis=0)[mask].mean(1)
            rows.append(
                dict(
                    run=name,
                    sample=sample,
                    group=label,
                    pairs=mask.sum(),
                    pp0_gap_s=g0[mask].sum(),
                    up_late_rank_s=inp[mask].sum(),
                    prior_busy_rank_s=queue[mask].sum(),
                    service_delta_rank_s=step.sum(),
                    service_abs_delta_rank_s=abs(step).sum(),
                    exposed_busy_slot_s=dwell[mask].sum(),
                    execution_slot_s=comp[mask].sum(),
                )
            )
    return rows


def measure(name, args):
    r = np.load(args.rows / (name + ".rows.npz"))
    z = np.load(args.stages / "strict" / (name + ".ext.npz"))
    v = load(args.runs, args.rows, name)
    np.testing.assert_allclose(
        v, np.load(args.stages / (name + ".stages.npz"))["v"], atol=1e-6, rtol=0
    )
    mass = np.load(args.mass / (name + ".edge.mass.npz"))
    x, a = z["x"], z["ages"]
    day = int(x[0, 1] // 86400) * 86400
    valid = mass["valid"]
    known, boot, *_ = events(v, x, a, r, valid, day)
    h, s, e, p = v.transpose(2, 0, 1)
    _, work, lag = pieces(v, boot)
    np.testing.assert_allclose(h[:, 0], r["x"][:, 0], atol=1e-6, rtol=0)
    dimg = np.zeros(8)
    with (args.runs / (name + ".runs.tsv")).open() as f:
        for line in f:
            if "dflash_" not in line or not line.rstrip().endswith("_fwd"):
                continue
            dev, _, left, right, _ = line.split()
            dimg[ORDER.index(dev)] += max(
                0, min(e[-1, 7], float(right)) - max(s[0, 0], float(left))
            )
    assert dimg[:7].sum() == 0 and dimg[7] > 0
    stages = []
    for j in range(8):
        delta = e[12:-12, j - 1] - p[12:-12, j] if j else e[:-24, -1] - p[12:-12, 0]
        stages.append(
            dict(
                run=name,
                stage=j,
                steps=len(v),
                target_s=work[:, j].sum(),
                draft_s=dimg[j],
                step_ms=1000 * work[:, j].mean(),
                p90_step_ms=1000 * np.percentile(work[:, j], 90),
                prev_finished_first_s=np.maximum(0, delta).sum(),
                upstream_finished_first_s=np.maximum(0, -delta).sum() if j else "",
                residual_s=lag[12:-12, j].sum(),
            )
        )
    x = x.copy()
    x[:, 1:7] -= day
    occupancy = histogram(name, v, x, valid, a)
    credit = credits(name, v, boot, known, r)
    np.testing.assert_allclose(
        credit[0]["gap_s"], occupancy[0]["pp0_gap_s"], atol=1e-5, rtol=0
    )
    np.testing.assert_allclose(
        credit[0]["prior12_s"], occupancy[-1]["pp0_gap_s"], atol=1e-5, rtol=0
    )
    return dict(
        depth=occupancy,
        gap=credit,
        stages=stages,
        context=neighbors(name, v, r, a, mass),
    )


def main():
    ap = argparse.ArgumentParser()
    for k in ("runs", "rows", "stages", "mass", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("names", nargs="+")
    args = ap.parse_args()
    results = [measure(n, args) for n in args.names]
    args.out.mkdir(exist_ok=True, parents=True)
    for key in results[0]:
        with (args.out / ("PP8_BUBBLE_" + key.upper() + "_JAN02.csv")).open("w") as f:
            out = csv.DictWriter(f, list(results[0][key][0]), lineterminator="\n")
            out.writeheader()
            for obj in results:
                for row in obj[key]:
                    out.writerow(
                        {
                            k: round(v, 6) if isinstance(v, (float, np.floating)) else v
                            for k, v in row.items()
                        }
                    )


if __name__ == "__main__":
    main()
