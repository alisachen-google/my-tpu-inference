"""Decompose matched P/D TTFT using the CRI room marker cache.

Use only timestamp-bracketed unique routes. Compare the same conversation
turns completed inside the joint window. A CPU checkpoint is not a TPU
completion or an isolated copy. Estimates use host clocks. Print the effect
of rejecting rather than clipping clock inversions. No raw request output.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from pp_route_bracket import bounded_routes

MARKERS = ("store_offer", "bootstrap", "admit")


def interval(start, ttft, stamps, tol):
    if len(stamps) != 4 or ttft <= 0:
        raise ValueError("Bad time vector")
    edges = np.array([start, *stamps, start + ttft], float)
    if not np.isfinite(edges).all():
        raise ValueError("Non-finite time")
    inverted = np.maximum.accumulate(edges) - edges
    if np.max(inverted) > tol:
        return None
    return np.diff(np.minimum(np.maximum.accumulate(edges), edges[-1]))


def events(path):
    by_room = defaultdict(dict)
    with path.open() as f:
        for line in f:
            room, ev, ts, old, info = json.loads(line)
            if ev not in MARKERS:
                continue
            r = by_room[room]
            if ev in r:
                r[ev] = None
            else:
                r[ev] = (ts, old, info)
    return by_room


def build(name, folders, tol):
    from pp_matched_landing import data

    clocks, routes, scratch = folders
    turns, obs = data(name, routes, scratch, 256)
    mapping = bounded_routes(
        Path("perreq", name + ".jsonl"), routes / name / "router.log", include_time=True
    )
    rooms = events(clocks / (name + ".cri"))
    out = {}
    stats = Counter()
    touched = set()
    for key, v in obs.items():
        t = turns[key]
        room = str(mapping[t.start]["room"])
        if room in touched:
            raise ValueError("Nonunique room")
        touched.add(room)
        r = rooms.get(room, {})
        if not all(r.get(x) for x in MARKERS):
            stats["incomplete"] += 1
            continue
        tags = [r[x][2] for x in MARKERS]
        if int(tags[0]["prompt"]) not in (
            v.prompt,
            (v.prompt - 1) // 256 * 256,
        ) or not all(int(q["prompt"]) == v.prompt for q in tags[1:]):
            stats["prompt_mismatch"] += 1
            continue
        phases = interval(
            t.start,
            v.ttft,
            [mapping[t.start]["decision_ns"] / 1e9, *(r[x][0] for x in MARKERS)],
            tol,
        )
        if phases is None:
            stats["clock_inversion"] += 1
            continue
        dev, host = (int(tags[2][x]) for x in ("device", "host"))
        if dev + host != v.p_cached:
            stats["hit_mismatch"] += 1
        out[key] = (phases, v, dev, host, tags[1].get("recalled") == "1")
    print(name, "usable", len(out), "checks", dict(stats))
    return turns, out


def compare(keys, a, b, seed=3172):
    if not keys:
        return None
    arr = np.array(
        [
            [
                (
                    *s[k][0],
                    s[k][1].ttft,
                    s[k][1].received,
                    s[k][2],
                    s[k][3],
                    float(s[k][4]),
                )
                for k in keys
            ]
            for s in [a, b]
        ]
    )
    if not np.allclose(arr[:, :, :5].sum(axis=-1), arr[:, :, 5], atol=2e-6, rtol=1e-8):
        raise ValueError("TTFT mismatch")
    ids, index = np.unique([k[0] for k in keys], return_inverse=True)
    sums = np.zeros((len(ids), 6))
    np.add.at(sums, index, arr[1, :, :6] - arr[0, :, :6])
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=4000)
    draws = (weights @ sums) / (weights @ np.bincount(index))[:, None]
    return dict(
        n=len(keys),
        sessions=len(ids),
        means=arr.mean(axis=1).round(5).tolist(),
        delta=(arr[1] - arr[0]).mean(axis=0).round(5).tolist(),
        ci=np.percentile(draws, [2.5, 97.5], axis=0).round(5).tolist(),
    )


def main(args):
    (x, a), (y, b) = [
        build(n, (args.clocks, args.routes, args.scratch), args.clock_ms / 1000)
        for n in args.names
    ]
    lo = max(min(t.start for t in v.values()) for v in [x, y])
    hi = min(max(t.end for t in v.values()) for v in [x, y])
    if not lo < hi:
        raise ValueError("No shared time")
    keys = sorted(
        k
        for k in a.keys() & b.keys()
        if all(lo <= q[k].start and q[k].end <= hi and q[k].rate > 0 for q in [x, y])
    )
    print(
        "client-to-route,route-to-offer,offer-to-bootstrap,bootstrap-to-checkpoint,checkpoint-to-token,total,received,device,host,recalled"
    )
    fixed = [
        k
        for k in keys
        if a[k][1].received == b[k][1].received
        and a[k][1].held == b[k][1].held
        and a[k][2:] == b[k][2:]
    ]
    for label, subset in [
        ("turn", keys),
        ("equal_io", [k for k in keys if a[k][1][:2] == b[k][1][:2]]),
        ("same_kv", fixed),
        ("same_kv_short", [k for k in fixed if a[k][1].received <= 8192]),
        ("same_kv_long", [k for k in fixed if a[k][1].received > 8192]),
        ("non_recalled", [k for k in keys if not a[k][4] and not b[k][4]]),
        ("same_held", [k for k in keys if a[k][1].held == b[k][1].held]),
    ]:
        print(label, json.dumps(compare(subset, a, b)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clocks", "routes", "scratch"):
        p.add_argument(k, type=Path)
    p.add_argument("names", nargs=2)
    p.add_argument("--clock-ms", type=float, default=0)
    main(p.parse_args())
