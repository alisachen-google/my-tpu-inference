"""Compare decode intervals for the very same profiled conversation turns.

Read from the private directory containing stall/ and perreq/. The two
positional paths are the event parent and rank/PJRT cache of phase_tail30.
Labels are descriptive. They include synchronization and host waits. This
is conditional on matched turns, and cannot estimate full-run throughput.

Print only aggregates. The rate interval resamples complete conversations
from the matched population. It does not cover machine or run variation.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple
import numpy as np

from curve_tail30 import overlap
from phase_tail30 import boundary, measure, route_index
from target_mix import extract, p90
from turn_eviction import routes


class Record(NamedTuple):
    rate: float
    prompt: int
    output: int
    worker: int
    rows: float
    context: float
    joins: int
    ttft: float
    ms: float
    target: float
    draft: float
    transition: float
    unassigned: float


def from_run(name, events, cache, al, max_ms, lower, upper, *, timed_routes=False):
    source = Path("perreq", name + ".jsonl")
    turns, dropped = extract(source)
    stats = json.loads(Path("stall", name + ".digest.json").read_text())
    assert not dropped and not stats["output_error"] and len(turns) == stats["good"]
    assert abs(p90(list(turns.values())) - stats["p90"]) < 0.011
    midnight = min(t.start for t in turns.values()) // 86400 * 86400
    assert max(t.end for t in turns.values()) <= midnight + 86400
    from pp_route_bracket import bounded_routes

    resolver = bounded_routes if timed_routes else routes
    mapping = resolver(source, events / name / "router.log")
    roles = route_index(events / name)
    workers = defaultdict(dict)
    for i, (key, t) in enumerate(turns.items()):
        route = mapping.get(t.start)
        if route:
            workers[roles[route["decision"]]][i] = t
    keys = list(turns)
    records = {}
    for w, rows in sorted(workers.items()):
        active = overlap(rows)
        stub = name + ".decode" + (str(w + 1) if w else "")
        cuts = boundary(cache / stub, max_ms)
        used = {
            i: t
            for i, t in rows.items()
            if i in active
            and t.rate > 0
            and t.output >= 128
            and t.start >= lower
            and t.end <= upper
        }
        if not used:
            continue
        shares, counts = measure(used, cuts, midnight)
        for (i, t), share, num in zip(used.items(), shares, counts, strict=True):
            if (
                not num
                or share.sum() < 0.95
                or abs(num * al / (t.output - 1) - 1) > 0.05
                or abs(t.rate * t.generation / (t.output - 1) - 1) >= 0.01
            ):
                continue
            ms = t.generation * 1000 / num
            target = ms * share[0]
            draft = ms * share[4]
            u = ms * (1 - share.sum())
            transition = ms - target - draft - u
            assert min(transition, u) >= -1e-5
            _, r, c, _, joins, _ = active[i]
            key = keys[i]
            assert key not in records
            records[key] = Record(
                t.rate,
                t.prompt,
                t.output,
                w,
                r,
                c,
                joins,
                t.ttft,
                ms,
                target,
                draft,
                transition,
                u,
            )
    print(name, "kept", len(records), "rated", sum(t.rate > 0 for t in turns.values()))
    return records


def rate_ci(keys, runs, trials):
    by_session = defaultdict(list)
    for i, k in enumerate(keys):
        by_session[k[0]].append(i)
    rng = np.random.default_rng(20261231)
    n = len(by_session)
    rates = np.array([[v[k].rate for k in keys] for v in runs])
    groups = list(by_session.values())
    differences = []
    for _ in range(trials):
        ids = [j for i in rng.integers(0, n, n) for j in groups[i]]
        x, y = np.quantile(rates[:, ids], 0.10, axis=1)
        differences.append(x - y)
    return np.quantile(differences, [0.025, 0.975])


def compare(names, runs, keys, label, trials):
    if not keys:
        print(label, "empty")
        return
    print(label, "n", len(keys), "sessions", len({k[0] for k in keys}))
    print("P90 then mean", *Record._fields[4:])
    for name, x in zip(names, runs, strict=True):
        a = np.array([x[k] for k in keys])
        print(
            name,
            round(float(np.quantile(a[:, 0], 0.1)), 3),
            np.mean(a[:, 4:], axis=0).round(4).tolist(),
        )
    if trials and len(keys) >= 100:
        print(
            "paired P90, first minus second, 95%",
            rate_ci(keys, runs, trials).round(3).tolist(),
        )


def report(args):
    bounds = []
    for n in args.names:
        ts, missing = extract(Path("perreq", n + ".jsonl"))
        assert ts and not missing
        bounds.append(
            (min(t.start for t in ts.values()), max(t.end for t in ts.values()))
        )
    lo = max(v[0] for v in bounds)
    hi = min(v[1] for v in bounds)
    assert hi > lo
    print("shared seconds", round(hi - lo, 3))
    a, b = runs = [
        from_run(
            n,
            args.events,
            args.cache,
            args.al,
            args.max_ms,
            lo,
            hi,
            timed_routes=args.timed_routes,
        )
        for n in args.names
    ]
    keys = sorted(a.keys() & b.keys(), key=repr)
    exact = [
        k for k in keys if a[k].prompt == b[k].prompt and a[k].output == b[k].output
    ]
    same = [k for k in keys if a[k].output == b[k].output]
    compare(args.names, runs, keys, "joint", args.trials)
    compare(args.names, runs, exact, "exact lengths", args.trials)
    compare(
        args.names,
        runs,
        [
            k
            for k in same
            if abs(a[k].rows - b[k].rows) <= 0.25
            and abs(a[k].context - b[k].context) <= 50000
        ],
        "same output, similar active streams and context",
        args.trials,
    )
    # Symmetric selection avoids defining the tail on only one measured arm.
    score = {k: min(a[k].rate, b[k].rate) for k in same}
    if score:
        cut = np.quantile(list(score.values()), 0.1)
        compare(
            args.names,
            runs,
            [k for k in same if score[k] <= cut],
            "slower in at least one run, same output",
            0,
        )
    for n, x in zip(args.names, runs, strict=True):
        print(
            n,
            "per worker: n, P90, mean cycle/target/draft/transition/unassigned ms in slow tenth",
        )
        for w in sorted({x[k].worker for k in keys}):
            d = np.array([x[k] for k in keys if x[k].worker == w])
            q = np.quantile(d[:, 0], 0.1)
            print(
                w,
                len(d),
                round(float(q), 2),
                np.mean(d[d[:, 0] <= q, 8:], axis=0).round(4).tolist(),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("events", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("names", nargs=2)
    p.add_argument("--al", type=float, required=True)
    p.add_argument("--max-ms", type=int, default=100)
    p.add_argument("--trials", type=int, default=2000)
    p.add_argument("--timed-routes", action="store_true")
    report(p.parse_args())
