"""Estimate PP0 queue and service intervals from first-admission records.

Join uniquely in both directions. Check CRI intervals against the wait time
reported by the scheduler to tenths of a second. Compare same-turn KV state
by D tokens held and received, P device and host hits and recall flag.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from pp_room_phases import build


def match(observations, records, slack):
    index = defaultdict(list)
    for i, r in enumerate(records):
        (
            stamp,
            lag,
            prompt,
            wait,
            full,
            promised,
            loaded,
            prefix,
            fresh,
            running,
            queue,
        ) = r
        if prefix + fresh != prompt or not -0.01 <= lag <= 1.05:
            continue
        index[int(prompt), int(fresh)].append(i)
    links = defaultdict(list)
    degree = Counter()
    for k, (boot, cut, prompt, new) in observations.items():
        for i in index[prompt, new]:
            r = records[i]
            if boot <= r[0] <= cut and abs(r[0] - boot - r[3]) <= slack:
                links[k].append(i)
                degree[i] += 1
    answer = {}
    for k, li in links.items():
        if len(li) != 1 or degree[li[0]] != 1:
            continue
        boot, cut, _, _ = observations[k]
        r = records[li[0]]
        answer[k] = (r[0] - boot, cut - r[0], r[3], r[10], r[5], r[6])
    return answer


def side(n, paths):
    turns, obs = build(n, paths[:3], 0)
    windows = {}
    for k, (ph, v, dev, host, recall) in obs.items():
        t = turns[k]
        if t.new >= 4096 and dev + host == v.p_cached:
            boot = t.start + sum(ph[:3])
            windows[k] = (boot, boot + ph[3], v.prompt, t.new)
    with (paths[3] / (n + ".first")).open() as f:
        records = [tuple(map(float, line.split())) for line in f]
    return turns, obs, windows, records


def pair(keys, a, b, x, y, seed=3172):
    if not keys:
        return None
    arr = np.array(
        [
            [
                [
                    *q[k],
                    obs[k][0][3],
                    obs[k][1].ttft,
                    obs[k][1].prompt - obs[k][1].p_cached,
                ]
                for k in keys
            ]
            for q, obs in ((x, a), (y, b))
        ],
        float,
    )
    if not np.allclose(arr[:, :, 0] + arr[:, :, 1], arr[:, :, 6], atol=2e-6, rtol=1e-8):
        raise ValueError("Checkpoint sum")
    ids, idx = np.unique([k[0] for k in keys], return_inverse=True)
    sums = np.zeros((len(ids), len(arr[0, 0])))
    np.add.at(sums, idx, arr[1] - arr[0])
    rng = np.random.default_rng(seed)
    weight = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=4000)
    draws = (weight @ sums) / (weight @ np.bincount(idx))[:, None]
    return dict(
        n=len(keys),
        sessions=len(ids),
        means=arr.mean(axis=1).round(5).tolist(),
        delta=(arr[1] - arr[0]).mean(axis=0).round(5).tolist(),
        ci=np.percentile(draws, [2.5, 97.5], axis=0).round(5).tolist(),
    )


def main(args):
    (u, a, j, r), (v, b, k, s) = [
        side(n, (args.clocks, args.routes, args.scratch, args.first))
        for n in args.names
    ]
    lo = max(min(t.start for t in q.values()) for q in (u, v))
    hi = min(max(t.end for t in q.values()) for q in (u, v))
    if lo >= hi:
        raise ValueError("No shared window")
    shared = sorted(
        t
        for t in a.keys() & b.keys()
        if all(lo <= q[t].start and q[t].end <= hi and q[t].rate > 0 for q in (u, v))
    )
    fixed = [
        t
        for t in shared
        if a[t][1].received == b[t][1].received
        and a[t][1].held == b[t][1].held
        and a[t][2:] == b[t][2:]
    ]
    big = [t for t in fixed if a[t][1].received > 8192]
    print(
        "pair counts",
        len(shared),
        len(fixed),
        len(big),
        "fresh>=4096",
        sum(t in j and t in k for t in big),
    )
    print(
        "bootstrap-to-schedule,schedule-to-checkpoint,wait-rounded,queue,host_promised,host_loaded,bootstrap-to-checkpoint,ttft,fresh"
    )
    for slack in args.slack:
        x, y = match(j, r, slack), match(k, s, slack)
        print("slack", slack, "eligible", len(j), len(k), "covered", len(x), len(y))
        for label, subset in [("all", shared), ("fixed", fixed), ("large", big)]:
            keys = [t for t in subset if t in x and t in y]
            print(label, json.dumps(pair(keys, a, b, x, y)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("clocks", "routes", "scratch", "first"):
        p.add_argument(name, type=Path)
    p.add_argument("names", nargs=2)
    p.add_argument("--slack", type=float, nargs="+", default=[0.06, 0.1, 0.5])
    main(p.parse_args())
