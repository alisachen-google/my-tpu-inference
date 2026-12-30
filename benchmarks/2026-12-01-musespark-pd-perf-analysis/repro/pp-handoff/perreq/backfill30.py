"""Replay admission decisions with measured lengths and a screen for service time.

From the benchmark folder prepare a private JSON with only per-worker lengths
and timing coefficients. Then run 'score' in a checkout with the real budget
tests. At each completion offer a bounded ready list ordered by first output
time. This bypasses sorting, producers, network, KV, arrivals, chunk stalls
and client dependencies. Results from the screen are not benchmark scores.
"""

import argparse
import importlib.util
import json
from pathlib import Path
from statistics import quantiles


def prepare(p):
    import numpy as np
    from satmodel30 import fit
    from stable30 import routed

    groups, _ = routed(p.name, p.events)
    curves = fit(np.concatenate([np.load(f) for f in p.fit]), p.maximum)
    source = [
        [[t.prompt, max(1, t.output - 1), bool(t.rate)] for t in rows]
        for rows in groups.values()
    ]
    with p.file.open("x") as f:
        json.dump({"curves": curves, "groups": source}, f)


def replay(data, curves, depth, limit, cap, floor, budget, al, impl=None, rank=0):
    active = []
    elapsed = busy = unsupported = 0
    admitted = 0
    speeds = []
    charges = [0] * len(data)
    work = [r[1] for r in data]
    start = [None] * len(data)
    head = 0
    pending = []
    calls = 0
    if impl:
        users = [impl.request(row[0], rid=f"r{i}") for i, row in enumerate(data)]
        for u in users:
            u.output_ids = range(8 + rank * 4)
    while active or pending or head < len(data):
        while len(pending) < depth and head < len(data):
            pending.append(head)
            head += 1
        remaining = budget - sum(data[i][0] for i in active)
        blocked = []
        expected = []
        for i in pending:
            count = len(active) + len(expected)
            if count >= cap or any(charges[j] >= limit for j in blocked):
                break
            if count >= floor and data[i][0] > remaining:
                if len(blocked) == limit or charges[i] >= limit:
                    break
                blocked.append(i)
            else:
                # Independently debit each older blocked item as soon as one fits.
                for j in blocked:
                    charges[j] += 1
                    assert charges[j] <= limit
                remaining -= data[i][0]
                expected.append(i)
        if impl and pending:
            actual, restored, retired = impl.admit(
                [users[i] for i in active],
                [users[i] for i in pending],
                budget=budget,
                floor=floor,
                cap=cap,
                bypasses=limit,
            )
            calls += 1
            assert len(actual) == len(expected)
            assert all(users[i] is r for r, i in zip(actual, expected, strict=True))
            assert not restored.called and not retired.called
            assert all(users[i].decode_join_bypasses == charges[i] for i in pending)
        for i in expected:
            assert start[i] is None
            start[i] = elapsed
            admitted += 1
            pending.remove(i)
            active.append(i)
        n = len(active)
        assert 0 < n <= cap
        step = min(work[i] for i in active)
        x = sum(data[i][0] for i in active) / 1e6
        base, slope, lo, hi = curves[str(n)]
        delta = step / al * (base + slope * x) / 1000
        busy += n * delta
        elapsed += delta
        if not lo <= x <= hi:
            unsupported += delta
        for i in active:
            work[i] -= step
            if not work[i] and data[i][2]:
                speeds.append(data[i][1] / (elapsed - start[i]))
        active = [i for i in active if work[i]]
    assert admitted == len(data)
    if impl:
        assert all(u.init_next_round_input.call_count == 1 for u in users)
    return elapsed, speeds, busy, unsupported, charges, calls


def score(p):
    data = json.loads(p.file.read_text())
    impl = None
    if p.check:
        spec = importlib.util.spec_from_file_location(
            "budget",
            Path("test/registered/unit/disaggregation/test_decode_prompt_budget.py"),
        )
        impl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(impl)
    assert p.depth >= p.cap and p.limit > 0
    for limit in (0, p.limit):
        runs = []
        for rows in data["groups"]:
            args = rows, data["curves"], p.depth, limit, p.cap, p.floor, p.budget, p.al
            a = replay(*args, impl=impl)
            if impl:
                assert replay(*args, impl=impl, rank=1) == a
            runs.append(a)
        span = max(r[0] for r in runs)
        total = sum(r[0] for r in runs)
        if not limit:
            reference = span
        rates = [x for r in runs for x in r[1]]
        counts = [x for r in runs for x in r[4]]
        print(
            "ready",
            p.depth,
            "limit",
            limit,
            "turns",
            len(counts),
            "passed",
            sum(x > 0 for x in counts),
            "max",
            max(counts),
            "inverse time",
            round(reference / span, 5),
            "modeled rate",
            round(quantiles(rates, n=10, method="inclusive")[0], 2),
            "average active",
            round(sum(r[2] for r in runs) / total, 3),
            "extrapolated fraction",
            round(sum(r[3] for r in runs) / total, 4),
            "paired admission checks",
            sum(r[5] for r in runs),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_subparsers(required=True)
    a = modes.add_parser("prepare")
    a.set_defaults(func=prepare)
    a.add_argument("file", type=Path)
    a.add_argument("name")
    a.add_argument("events", type=Path)
    a.add_argument(
        "--maximum",
        type=int,
        default=4,
        help="Largest observed per-worker row count to fit.",
    )
    a.add_argument("--fit", nargs="+", type=Path, required=True)
    b = modes.add_parser("score")
    b.set_defaults(func=score)
    b.add_argument("file", type=Path)
    b.add_argument("--depth", type=int, default=8)
    b.add_argument("--limit", type=int, default=4)
    b.add_argument("--cap", type=int, default=4)
    b.add_argument("--floor", type=int, default=2)
    b.add_argument("--budget", type=int, default=524288)
    b.add_argument("--al", type=float, default=4.05)
    b.add_argument("--check", action="store_true")
    options = ap.parse_args()
    options.func(options)
