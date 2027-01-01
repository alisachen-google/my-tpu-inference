"""Isolate measured cycle components from unobserved arrival changes.

The median cycle in each original band is the clock. Alter a component only
by subtracting the median of paired, adjusted cycle durations and interpolating.
The unmodified branch reproduces original arrivals; all other rows are diagnostics.
"""

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from pp_client_acceptance import load, validate
from pp_client_barriers import plan
from pp_ratio_budget import curve

from pp_feedback_decode import exercise, report
from pp_feedback_gates import construct


def gates(x, side, cap, style):
    assert style in (
        "naive",
        "lane",
        "mobile",
        "early",
        "tight",
        "later",
        "inferred",
        "allmobile",
    )
    if style == "naive":
        return x, None, 0
    fast = style in ("mobile", "early", "allmobile", "later")
    no_missing = style not in ("allmobile", "inferred")
    g = construct(
        x,
        side,
        cap,
        band=0.10 if style == "tight" else 0.5,
        slack=0.25 if style == "later" else 0.05,
        share=0.5 if style == "early" else 1.0,
        strict=no_missing,
    )
    y = x.copy()
    y[:, 3] -= np.asarray(g.reclaim)
    assert np.all(y[:, 3] >= y[:, 2] - 1e-8)
    k = sum(t > 0 for t in g.reclaim)
    g = replace(g, reclaim=[0] * len(x))
    return y, None if fast else g, k


def bands(clocks, name, table, width=131072):
    a = np.load(clocks / (name + ".stable.npy"), mmap_mode="r")
    assert np.allclose(a[:, 4], a[:, 5:8].sum(axis=1))
    out = {}
    for n in range(1, int(max(a[:, 2])) + 1):
        part = a[a[:, 2] == n, :8]
        bucket = part[:, 3].astype(int) // width
        xs, ts, cnts = table[n]
        out[n] = []
        for x, t, c in zip(xs, ts, cnts, strict=True):
            b = part[bucket == int(x) // width]
            assert len(b) == c and abs(float(np.median(b[:, 4])) / 1000 - t) < 1e-9
            out[n].append(b[:, 4:8])
    return out


def cycle(table, bins, stage, frac, row):
    idx = {"all": 0, "target": 1, "draft": 2, "remaining": 3}
    assert 0 <= frac <= 1
    out = table.copy()
    for n, samples in bins.items():
        if row and n != row:
            continue
        xs, ts, cnts = table[n]
        if stage == "increment":
            # Take a fraction of the target duration above the shortest band.
            floor = min(np.median(s[:, 1]) for s in samples)
            new = [
                np.median(b[:, 0] - frac * np.maximum(b[:, 1] - floor, 0)) / 1000
                for b in samples
            ]
        else:
            new = [np.median(b[:, 0] - frac * b[:, idx[stage]]) / 1000 for b in samples]
        assert min(new) > 0 and np.max(np.array(new) - ts) < 1e-8
        out[n] = (xs, new, cnts)
    return out


def prefirst(x, stage, frac):
    assert 0 <= frac <= 1
    if frac == 0:
        return x
    y = x.copy()
    route = np.maximum(x[:, 1], x[:, 2])
    cut = np.clip(x[:, 10], route, x[:, 3])
    if stage == "all":
        gain = x[:, 3] - route
    else:
        gain = np.where(
            x[:, 11] == 1, cut - route if stage == "upto" else x[:, 3] - cut, 0.0
        )
    y[:, 3] = np.maximum(route, x[:, 3] - frac * gain)
    return y


def variants(cap):
    yield "target", 0.0, 0, "all", 0.0
    for smallest in (0.0001, 0.001, 0.01):
        yield "target", smallest, 0, "all", 0.0
    for stage in ("target", "draft", "remaining", "all", "increment"):
        for frac in (
            [0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20]
            if stage in ("target", "all")
            else [0.10, 0.20, 0.50, 0.75]
        ):
            yield stage, frac, 0, "all", 0.0
    for row in range(1, cap + 1):
        for frac in (0.05, 0.10):
            yield "target", frac, row, "all", 0.0
    for step in ("all", "upto", "after"):
        for frac in (0.025, 0.05, 0.10, 0.20, 0.50):
            yield "target", 0.0, 0, step, frac
    for v in [0.025, 0.05, 0.075, 0.10, 0.125, 0.15]:
        for u in [0.025, 0.05, 0.10, 0.20]:
            yield "target", v, 0, "all", u


def output(out, x, w, price):
    result = report(x, w, out)
    s, r, f, e = out[:4]
    tok = x[:, 5] + x[:, 6]
    order = np.argsort(e)
    a, b = e[order[np.searchsorted(np.cumsum(tok[order]) / tok.sum(), [0.10, 0.90])]]
    middle = (e > a) & (e <= b)
    measured = middle & (x[:, 8] > 0)
    t = tok[middle].sum() / 12 / (b - a)
    p = np.quantile(
        x[measured, 8] * (x[measured, 4] - x[measured, 3]) / (e - f)[measured], 0.1
    )
    lo, hi = price[0][0], price[0][-1]

    def comp(rate, speed):
        return rate / np.interp(speed, *price) if lo <= speed <= hi else np.nan

    return {
        **result,
        "mid_total": t,
        "mid_output": x[middle, 6].sum() / 12 / (b - a),
        "mid_p90": p,
        "mid_ratio": comp(t, p),
        "ratio": comp(result["total"], result["p90"]),
        "wait_mean": (f - r).mean(),
    }


def main():
    p = argparse.ArgumentParser()
    for k in ["requests", "clients", "clocks", "price"]:
        p.add_argument(k, type=Path)
    p.add_argument("name")
    p.add_argument("names", nargs="+")
    p.add_argument("--modes", nargs="+", default=["barrier", "near", "chain"])
    p.add_argument("--style", default="lane")
    a = p.parse_args()
    roots, x, w, cap, table = load(
        a.requests, a.clients, a.clocks, a.name, a.names, "local"
    )
    bins = bands(a.clocks, a.name, table)
    vr = curve(a.price)
    side = x[:, 0].astype(int)
    writer = None
    rules = {m: plan(x, roots, m) for m in a.modes}
    for r in rules.values():
        validate(x, w, cap, table, r, side)
    source, g, count = gates(x, side, cap, a.style)
    missing = (x[:, 11] == 0).sum()
    for d, rate, row, p, shift in variants(cap):
        adjusted = cycle(table, bins, d, rate, row) if rate else table
        input_x = prefirst(source, p, shift)
        for mode, rule in rules.items():
            z = exercise(input_x, w, adjusted, rule, side, cap, gates=g)
            if not rate and not shift and g:
                np.testing.assert_allclose(z[3], x[:, 4], atol=1e-5, rtol=0)
            score = output(z, x, w, vr)
            fields = dict(
                name=a.name,
                style=a.style,
                adjusted=count,
                mode=mode,
                cap=cap,
                turns=len(x),
                unmatched=missing,
                stage=d,
                saved=rate,
                only_row=row,
                part=p,
                earlier=shift,
                **score,
            )
            if writer is None:
                writer = csv.DictWriter(sys.stdout, list(fields), lineterminator="\n")
                writer.writeheader()
            writer.writerow(
                {
                    k: round(float(v), 7) if isinstance(v, (float, np.floating)) else v
                    for k, v in fields.items()
                }
            )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
