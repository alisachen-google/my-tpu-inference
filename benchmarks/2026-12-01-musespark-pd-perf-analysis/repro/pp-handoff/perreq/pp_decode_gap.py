"""Attribute 1P2D imbalance to arrival and first-token cohorts separately.

Work inside the private run directory. The ID join stays in memory. Logs
use the stall/<name>.{prefill,decode0,decode1}.gz naming convention.
Use the integer P queue clock from pp_busy_ranks for direct comparison.
The CLI takes an output CSV, a run name, its D cap and the router log.
"""

from pp_route_bracket import bounded_routes
from pp_cc76_timeline import values, stamp
from pp_busy_ranks import edges, queue
from pp_pilot_windows import events
from pathlib import Path
import numpy as np
import re
import gzip
import csv
import argparse
from collections import defaultdict


def derive(n, router, cap):
    prof = Path("perreq", n + ".jsonl")
    log = bounded_routes(prof, router, include_time=True)
    byroom = {str(r["room"]): r["decision"] for r in log.values()}
    assert len(byroom) == len(log)
    lo, hi = edges(n)
    left, right = lo // 10**6, hi // 10**6
    q = queue(n, left, right)
    sides = {}
    d = defaultdict(list)
    for j in range(2):
        with gzip.open(Path("stall", n + ".decode" + str(j) + ".gz")) as f:
            for line in f:
                if b" TP0 " not in line[:48]:
                    continue
                if b"[dram-offload-trace]" in line and b"ev=store_offer " in line:
                    room = re.search(rb"\broom=(\S+)", line)[1].decode()
                    if room in byroom:
                        assert sides.setdefault(byroom[room], j) == j
                if b"] Decode batch," not in line:
                    continue
                t = stamp(line) - left
                if 0 <= t < len(q):
                    v = values(line)
                    a, b, c, k = [
                        v[key]
                        for key in (
                            "running-req",
                            "prealloc-req",
                            "transfer-req",
                            "queue-req",
                        )
                    ]
                    d[t, j].append((a, b, c, k, int(a < cap and not k and c > 0)))
    assert len(sides) == 2
    ds = np.full((len(q), 2, 5), np.nan)
    for k, v in d.items():
        ds[k] = np.mean(v, axis=0)
    rows = []
    measured = events(prof)
    for start, end, p, out, ft, _ in measured:
        if start / 1e9 not in log:
            continue
        r = log[start / 1e9]
        side = sides[r["decision"]]
        policy = {"sticky": 0, "fallback_no_affinity": -1, "fallback_overloaded": 1}[
            r["policy"]
        ]
        ref = {sides[k]: v for k, v in r["sampled_references"]}
        rows.append(
            [
                r["decision_ns"] / 1e9 - left,
                start / 1e9 + ft / 1000 - left,
                end / 1e9 - left,
                side,
                policy,
                ref[0],
                ref[1],
                p,
                out,
            ]
        )
    return np.array(rows), ds, q, len(measured)


def streams(y, q):
    m = np.zeros((len(q), 2))
    for r, f, e, j, *_ in y:
        for t in range(int(f), int(e) + 1):
            if 0 <= t < len(q):
                m[t, int(j)] += max(0, min(e, t + 1) - max(f, t))
    return m


def summarize(name, cap, y, ds, q, total):
    m = streams(y, q)
    route, first, end, side, policy, s0, s1, _, out = y.T
    assert len(y) <= total and np.all(first >= 0) and np.all(route >= 0)
    assert np.all(end <= len(q)) and np.all(side.astype(int) == side)
    assert np.isclose(m.sum(), np.maximum(end - first, 0).sum(), rtol=0, atol=0.001)
    for label, mask in [
        ("all", np.ones(len(q), dtype=bool)),
        ("5+", q >= 5),
        ("0-4", (q >= 0) & (q < 5)),
    ]:
        if not mask.any():
            continue
        for j in (0, 1):
            r = (side == j) & mask[route.astype(int)]
            f = (side == j) & mask[first.astype(int)]
            d = ds[mask, j]
            seen = np.isfinite(d[:, 0])
            a = ds[:, 1 - j, 3]
            full_peer = (m[:, 1 - j] >= cap - 0.25) & (a >= 1)
            gaps = np.maximum(0, cap - m[:, j])
            role_score = [s0, s1][j]
            cold = r & (policy < 0)
            rec = dict(
                name=name,
                queue=label,
                role="D" + str(j),
                matched=len(y),
                completed=total,
                cap=cap,
                bins=mask.sum(),
                sampled=seen.sum(),
                routed=r.sum(),
                fresh=cold.sum(),
                above_minimum=(cold & (role_score > np.minimum(s0, s1) + 1)).sum(),
                sticky=(r & (policy == 0)).sum(),
                spills=(r & (policy > 0)).sum(),
                routed_output=out[r].sum(),
                first=f.sum(),
                first_and_routed=(f & r).sum(),
                first_output=out[f].sum(),
                first_mean_output=out[f].mean() if f.any() else None,
                first_ge_2048=(f & (out >= 2048)).sum(),
                first_after_s=(end - first)[f].sum(),
                stream_s=m[mask, j].sum(),
                streams=m[mask, j].mean(),
                vacancy_s=gaps[mask].sum(),
                peer_full_queued_s=gaps[mask & full_peer].sum(),
            )
            for k, key in enumerate(
                [
                    "running",
                    "prealloc",
                    "transfer",
                    "ready",
                    "under_without_ready_with_transfer",
                ]
            ):
                rec[key] = d[seen, k].mean() if seen.any() else None
            yield {
                k: round(v, 6) if isinstance(v, float) else v for k, v in rec.items()
            }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("name")
    p.add_argument("cap", type=int)
    p.add_argument("router", type=Path)
    a = p.parse_args()
    metrics = derive(a.name, a.router, a.cap)
    records = list(summarize(a.name, a.cap, *metrics))
    with a.out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
