"""Align PP0 host dispatch of all unambiguous request sizes to demand clocks.

Only write deidentified local numeric arrays in a private temporary folder.
Retain original boot and checkpoint limits. Use only complete matches with
one initial launch, the same prompt and hit length and unique CRI time.
"""

import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from pp_peak_work import records, raw, assign, Trace
from pp_restore_inputs import tracks


def enrich(n, opts, trace):
    source = np.load(opts.memo / (n + ".rows.npz"))
    batches, owners = source["x"], source["owners"]
    point, _, _ = records(n, opts, trace)
    full, small, diag = raw(n, opts, batches)
    rows = assign(n, opts, batches, owners, point, full, small, diag)
    with np.load(opts.demand / (n + ".demand.npz")) as z:
        x = z["x"]
        g = [z["q0"], z["q1"]]
    refs = {(a[4], int(a[7]), int(a[9] + a[10])): i for i, a in enumerate(x)}
    assert len(refs) == len(x)
    days = int(x[0, 1] // 86400) * 86400
    first = {}
    last = {}
    for i, p, w, j in owners:
        if j in rows:
            first.setdefault(j, i)
            last[j] = i
    ages = np.full((len(x), 10), -1.0, dtype=float)
    cs = Counter()
    dev_end, duration, gap = tracks(opts.steps / (n + ".runs.tsv"), batches)
    for j, r in rows.items():
        if (r["cut"], r["p"], r["pc"]) not in refs:
            cs["missing"] += 1
            continue
        i = refs[(r["cut"], r["p"], r["pc"])]
        o = x[i]
        assert abs(o[5] - r["ft"]) < 1e-5 and abs(o[4] - r["cut"]) < 1e-5
        assert ages[i, 0] == -1
        a = first[j]
        b = last[j]
        assert a <= b and abs(batches[a, 0] + days - r["at"]) < 1e-6
        if r["at"] < o[3]:
            cs["early"] += 1
        elif r["at"] > o[4]:
            cs["late"] += 1
        ages[i] = [
            a,
            b,
            r["at"],
            days + batches[b, 0],
            dev_end[a, 7] + days,
            dev_end[b, 7] + days,
            r["boot"],
            r["held"],
            r["recalled"],
            r["offer"],
        ]
    seen = ages[:, 0] >= 0
    small = (x[:, 7] - x[:, 9] - x[:, 10]) < 4096
    for label, m in [
        ("short", seen & small),
        ("long", seen & ~small & (x[:, 6] > x[:, 3])),
    ]:

        def pct(z):
            return np.round(
                np.quantile(z[m], [0.01, 0.25, 0.5, 0.75, 0.99]), 4
            ).tolist()

        print(
            n,
            label,
            int(m.sum()),
            "issue",
            pct(ages[:, 2] - x[:, 6]),
            "launch-boot",
            pct(ages[:, 2] - x[:, 3]),
            "last-check",
            pct(ages[:, 5] - x[:, 4]),
            "first-last",
            pct(x[:, 5] - ages[:, 5]),
            flush=True,
        )
    print(n, "enriched", int(seen.sum()), len(x), dict(cs), flush=True)
    np.savez(opts.out / (n + ".ext.npz"), x=x, q0=g[0], q1=g[1], ages=ages)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("steps", "memo", "clocks", "routes", "holds", "demand", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--cache", type=Path)
    a = p.parse_args()
    trace = Trace()
    for n in a.names:
        enrich(n, a, trace)
