"""Attribute P-side HBM vs host tiers using unambiguous joins.

Inputs are private. Only aggregate counts are emitted. A prefix must have a
unique first occurrence in its client's TTFT interval and the reverse join
must be unique. Multi-sequence batches and repeated lengths may be absent.
The matched subset is a diagnostic and cannot replace full-run counters.
"""

import argparse
import datetime as dt
import gzip
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from target_mix import extract

BATCH = re.compile(
    r"Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), #hbm-hit-token: (\d+), #host-hit-token: (\d+)"
)
DIAG = re.compile(
    r"Recompute diag: rid=(\S+) isl=(\d+) waited=([.\d]+)s full_kv_hit=(\d+) swa_branch=(\S+) host_promised=(\d+) host_loaded=(\d+) prefix=(\d+) uncached=(\d+)"
)


def readrows(name, lo, hi):
    bat = []
    diag = {}
    with gzip.open(Path("stall", name + ".prefill.gz"), "rt", errors="ignore") as f:
        for line in f:
            if not ("Prefill batch" in line or "Recompute diag:" in line):
                continue
            if not re.search(r" (?:PP0|TP0) ", line[:48]):
                continue
            stamp = (
                dt.datetime.fromisoformat(line[1:20]).replace(tzinfo=dt.UTC).timestamp()
            )
            if stamp < lo - 3 or stamp > hi + 2:
                continue
            if m := BATCH.search(line):
                seq, new, cache, hbm, host = map(int, m.groups())
                bat.append((stamp, seq, new, cache, hbm, host))
            elif m := DIAG.search(line):
                rid, isl, wait, full, branch, prom, load, prefix, new = m.groups()
                diag.setdefault(
                    rid,
                    (
                        stamp,
                        int(isl),
                        int(full),
                        int(prom),
                        int(load),
                        int(prefix),
                        int(new),
                        float(wait),
                        branch != "None",
                    ),
                )
    return np.array(bat), np.array(list(diag.values())).reshape(-1, 9)


def join(by, kvs, keyfn, slack):
    cand = defaultdict(list)
    counts = defaultdict(int)
    for k, v in kvs.items():
        for i, t in by.get(keyfn(v), ()):
            if t + 1 + slack >= v.start and t <= v.start + v.ttft + slack:
                cand[k].append(i)
                counts[i] += 1
    return {k: r[0] for k, r in cand.items() if len(r) == 1 and counts[r[0]] == 1}


def maps(name, turns, a, b, slack):
    batches, diag = readrows(name, a, b)
    rows = {k: v for k, v in turns.items() if a <= v.start and v.end <= b}
    one = defaultdict(list)
    for i, (t, n, _, cached, h, d) in enumerate(batches):
        if n == 1 and cached > 0 and cached == h + d:
            one[cached].append((i, t))
    by = defaultdict(list)
    for i, r in enumerate(diag):
        t, p, _, _, _, pref, *_ = r
        by[p, pref].append((i, t))
    bm = join(one, turns, lambda r: r.prompt - r.new, slack)
    dm = join(by, turns, lambda r: (r.prompt, r.prompt - r.new), slack)
    m = (batches[:, 0] >= np.ceil(a)) & (batches[:, 0] < np.floor(b))
    v = batches[m & (batches[:, 3] > 0)]
    print(
        name,
        "valid rows",
        len(rows),
        "batches cached, tier mismatch, single, joined",
        len(v),
        int((v[:, 3] != v[:, 4:6].sum(axis=1)).sum()),
        int((v[:, 1] == 1).sum()),
        len(bm),
    )
    print("Device share of cached tokens by batch kind. count cached_M share%")
    for label, flt in [
        ("all", v[:, 3] > 0),
        ("single", v[:, 1] == 1),
        ("multi", v[:, 1] > 1),
    ]:
        z = v[flt]
        print(
            label,
            len(z),
            round(z[:, 3].sum() / 1e6, 2),
            round(100 * z[:, 4].sum() / max(z[:, 3].sum(), 1), 3),
        )
    print("diag thresholded, matched", len(diag), len(dm))
    if len(diag):
        x = diag[(diag[:, 0] >= a) & (diag[:, 0] < b)]
        print(
            "diag promised loaded FULL-minus-prefix+ branch",
            *[
                int(vv)
                for vv in [
                    x[:, 3].sum(),
                    x[:, 4].sum(),
                    np.maximum(0, x[:, 2] - x[:, 5]).sum(),
                    x[:, 8].sum(),
                ]
            ],
        )
    overlap = bm.keys() & dm.keys()
    print(
        "both joins, same host tokens",
        len(overlap),
        sum(batches[bm[k], 5] == min(diag[dm[k], 3:5]) for k in overlap),
    )
    stats = {}
    for lab, idx in [("single", bm), ("diag", dm)]:
        stats[lab] = {}
        for k, i in idx.items():
            if k not in rows:
                continue
            r = rows[k]
            host = batches[i, 5] if lab == "single" else min(diag[i, 3:5])
            cache = r.prompt - r.new
            if not 0 <= host <= cache:
                continue
            stats[lab][k] = (cache, host, r.prompt, r.output, r.ttft, r.rate)
    return stats


def summary(arms, lab):
    both = sorted(arms[0][lab].keys() & arms[1][lab].keys())
    if not both:
        return
    data = np.array([[s[lab][k] for k in both] for s in arms])
    print(lab, "paired", len(both), "conversations", len({k[0] for k in both}))
    exact = (
        (data[0, :, 0] == data[1, :, 0])
        & (data[0, :, 0] > 0)
        & (data[0, :, 3] == data[1, :, 3])
        & (abs(data[0, :, 2] - data[1, :, 2]) <= 8)
    )
    for tag, mask in [
        ("all", data[0, :, 0] > 0),
        ("same cached, output, prompt within 8 tokens", exact),
    ]:
        print(tag, mask.sum())
        if not mask.any():
            continue
        for v in data[:, mask]:
            print(
                "total Mcached Mhost on-chip % ttft",
                round(v[:, 0].sum() / 1e6, 3),
                round(v[:, 1].sum() / 1e6, 3),
                round(100 * (1 - v[:, 1].sum() / v[:, 0].sum()), 3),
                round(v[:, 4].mean(), 3),
            )
    x, y = data[:, exact]
    print(
        "difference in host load, paired TTFT. n, sum host diff (M), mean TTFT of first/second (s)"
    )
    for tag, mask in [
        ("Amore", (x[:, 1] - y[:, 1]) > 65536),
        ("Bmore", (y[:, 1] - x[:, 1]) > 65536),
        ("eq", x[:, 1] == y[:, 1]),
        ("AhostBdevice", (x[:, 1] == x[:, 0]) & (y[:, 1] == 0)),
        ("BhostAdevice", (y[:, 1] == y[:, 0]) & (x[:, 1] == 0)),
    ]:
        if mask.any():
            print(
                tag,
                int(mask.sum()),
                round((x[mask, 1] - y[mask, 1]).sum() / 1e6, 3),
                round(x[mask, 4].mean(), 3),
                round(y[mask, 4].mean(), 3),
            )
    for lo, hi in [
        (0, 65536),
        (65536, 131072),
        (131072, 262144),
        (262144, 524288),
        (524288, 1048577),
    ]:
        m = (x[:, 0] >= lo) & (x[:, 0] < hi)
        if m.any():
            print(
                "prefix",
                lo,
                int(m.sum()),
                round(100 * (1 - x[m, 1].sum() / x[m, 0].sum()), 2),
                round(100 * (1 - y[m, 1].sum() / y[m, 0].sum()), 2),
                round((x[m, 1] - y[m, 1]).sum() / 1e6, 3),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs=2)
    p.add_argument("--slack", type=float, default=0.0)
    a = p.parse_args()
    turns = [extract(Path("perreq", n + ".jsonl"))[0] for n in a.names]
    lo = max(min(t.start for t in v.values()) for v in turns)
    hi = min(max(t.end for t in v.values()) for v in turns)
    r = [maps(n, t, lo, hi, a.slack) for n, t in zip(a.names, turns, strict=True)]
    for lab in ["single", "diag"]:
        summary(r, lab)


if __name__ == "__main__":
    main()
