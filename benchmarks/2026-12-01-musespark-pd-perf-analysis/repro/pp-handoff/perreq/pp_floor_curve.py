"""Replay the D floor and optional rows against measured per-batch cycle times.

Inputs are aggregates assembled inside the private working directory. Only
the candidate picker's immutable lengths, queue order, and bypass counts
are visible to it. The event loop consumes output lengths after selection.
Every policy serves the same requests on the same D. No routing feedback,
KV pressure, client dependency or P idle time is simulated. Use this to
screen ideas, never to create benchmark or cost dashboard points.
"""

import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from pp_adaptive_join import load
from pp_join_screen import available
from satmodel30 import fit, routed


def prepare(stable, routes, out, name):
    a = np.load(stable / (name + ".stable.npy"), mmap_mode="r")
    assert np.max(a[:, 2]) == 5
    original = fit(a, 5)
    misses = []
    workers, zero = routed(name, routes, misses, timed_routes=True)
    record = dict(
        rank=sorted(workers),
        missing=len(misses),
        linear=np.array(list(original.values())),
    )
    for d, rows in sorted(workers.items()):
        record["d%d" % d] = np.array(
            [
                (t.start - zero, t.ttft, t.prompt, t.output, int(t.rate > 0))
                for t in rows
            ]
        )
    # Fit a measured, clipped timing curve. A 400-cycle cutoff in the
    # straight-line fit leaves few supported lengths for partially full
    # batches. Use smaller bins independently of the candidate's schedule.
    for n in range(1, 6):
        part = a[a[:, 2] == n]
        keys = part[:, 3].astype(np.int64) // 131072
        values = []
        for k in sorted(set(keys)):
            obs = part[keys == k]
            if len(obs) >= 32:
                values.append((np.mean(obs[:, 3]), np.median(obs[:, 4]), len(obs)))
        assert len(values) >= 2 and min(t for x, t, k in values) > 0
        record["time%d" % n] = np.asarray(values)
    np.savez_compressed(out / (name + ".floor.npz"), **record)
    print(name, sum(map(len, workers.values())), len(misses), len(a), file=sys.stderr)


def service(data, model):
    linear = data["linear"]
    knots = {n: data["time%d" % n] for n in range(1, 6)}
    if model == "empirical":
        return {k: (v[:, 0].copy(), v[:, 1].copy()) for k, v in knots.items()}
    # Use the original per-size least-squares fits as sensitivity only.
    assert model == "linear"
    return {n: tuple(float(z) for z in a) for n, a in enumerate(linear, 1)}


def batch_ms(t, n, x):
    if len(t[n]) == 2:
        xs, ys = t[n]
        return float(np.interp(x, xs, ys)), not xs[0] <= x <= xs[-1]
    a, b, lo, hi = t[n]
    return a + b * x / 1e6, not lo <= x / 1e6 <= hi


def choose(ops, engine, live, queue, slots, limit, floor, budget, target, charge=0):
    """Ordinary users with eligible device state, no priority or probes."""
    if not queue or slots <= 0:
        return []
    goal, select = ops
    items = queue
    if limit and len(items) > slots:
        if not budget:
            if target == -1:
                target = goal(engine, live, queue)
            return (
                select(queue, live, slots, target, limit)
                if target > 0
                else queue[:slots]
            )
        if len(live) < floor and target > 0:
            items = select(
                queue,
                live,
                min(slots, floor - len(live)),
                target,
                limit,
                keep_remaining=True,
            )
    if not budget:
        return items[:slots]
    credit = budget - sum(len(r.origin_input_ids) + charge for r in live)
    accepted = []
    passed = []
    for r in items:
        if len(accepted) >= slots:
            break
        n = len(r.origin_input_ids) + charge
        if len(live) + len(accepted) >= floor and n > credit:
            if len(passed) >= limit:
                break
            slots = min(slots, len(accepted) + limit - r.decode_join_bypasses)
            passed.append((r, len(accepted)))
            continue
        accepted.append(r)
        credit -= n
    for r, k in passed:
        r.decode_join_bypasses += len(accepted) - k
    return accepted


def streams(data, d, release, extra):
    x = data["d%d" % d]
    if release in ("continuous", "first"):
        start = x[:, 0] + x[:, 1]
        clock = x[:, 0]
    else:
        base, ph = extra
        np.testing.assert_array_equal(x, base["d%d" % d])
        m = ph["d%d" % d]
        start = available(x, base["q%d" % d], m, release)
        clock = np.where(np.isnan(m[:, 0]), x[:, 0], m[:, 0])
    z = np.argsort(start, kind="stable")
    ranks = np.argsort(np.argsort(clock[z], kind="stable"), kind="stable")
    return [
        (
            j,
            int(ranks[j]) * 4096 - int(x[i, 2]),
            int(x[i, 2]),
            max(1, int(x[i, 3]) - 1),
            float(start[i] - start[z[0]]),
            bool(x[i, 4]),
        )
        for j, i in enumerate(z)
    ]


def worker(ops, rows, times, model, limit, cap, floor, budget, target):
    users = [
        NS(index=i, key=score, origin_input_ids=range(prompt), decode_join_bypasses=0)
        for i, score, prompt, _, _, _ in rows
    ]
    saturated = model == "continuous"
    live = []
    ready = []
    rates = []
    waits = []
    now = work = busy = outside = blocked = full = completed = 0.0
    cursor = 0
    owner = NS()
    while live or ready or cursor < len(rows):
        if not live and not ready and not saturated:
            now = max(now, rows[cursor][4])
        slots = cap - len(live)
        while cursor < len(rows):
            if saturated:
                if len(ready) >= slots + limit:
                    break
            elif rows[cursor][4] > now + 1e-9:
                break
            ready.append(users[cursor])
            cursor += 1
        ready.sort(key=lambda r: r.key)
        selected = choose(
            ops,
            owner,
            [r for r, _, _ in live],
            ready,
            slots,
            limit,
            floor,
            budget,
            target,
        )
        for r in selected:
            ready.remove(r)
            if not saturated:
                waits.append(now - rows[r.index][4])
            live.append((r, now, rows[r.index][3]))
        n = len(live)
        assert 0 < n <= cap
        ms, extrap = batch_ms(
            times, n, sum(len(r.origin_input_ids) for r, _, _ in live)
        )
        step = min(left for r, start, left in live)
        # Fixed expected progress per verification. A new arrival can fill
        # an empty slot even when an older user did not fit the budget.
        al = 4.05
        if not saturated and n < cap and cursor < len(rows):
            step = min(step, max(1, np.ceil((rows[cursor][4] - now) * 1000 / ms)) * al)
        dt = step * ms / al / 1000
        if n < cap and ready:
            blocked += dt
        if n == cap:
            full += dt
        if extrap:
            outside += dt
        now += dt
        work += dt
        busy += dt * n
        completed += step * n
        survivors = []
        for r, begin, left in live:
            if left > step + 1e-9:
                survivors.append((r, begin, left - step))
            elif rows[r.index][5]:
                rates.append(rows[r.index][3] / (now - begin))
        live = survivors
    assert max(r.decode_join_bypasses for r in users) <= limit
    assert abs(completed - sum(y[3] for y in rows)) < 1e-4
    return rates, waits, now, work, busy, outside, blocked, full, completed


def cases():
    for cap in (4, 5):
        for target in (0, -1, 196608, 229376):
            yield cap, 1, 0, target
    for kb in range(512, 1537, 128):
        yield 5, 4, kb * 1024, 0
    yield 5, 4, 655360, 229376


def aggregate(ts):
    rates = [t for v in ts for t in v[0]]
    waits = [t for v in ts for t in v[1]]
    elapsed = max(v[2] for v in ts)
    work, busy, outside, blocked, full, progress = np.sum([a[3:] for a in ts], axis=0)
    return dict(
        p90=np.percentile(rates, 10),
        elapsed=elapsed,
        per_busy=progress / work,
        wait99=np.percentile(waits, 99) if waits else None,
        mean_rows=busy / work,
        outside=100 * outside / work,
        under=100 * blocked / work,
        full=100 * full / work,
    )


def run(a):
    ops = load(a.source)
    out = None
    for p in a.inputs:
        data = np.load(p, allow_pickle=False)
        name = p.name.split(".")[0]
        assert len(data["rank"]) == 2
        for release in a.release:
            extra = None
            if release in ("admit", "snapshot"):
                extra = tuple(
                    np.load(a.clocks / (name + "." + k + ".npz"))
                    for k in ("input", "phase")
                )
            workers = [streams(data, d, release, extra) for d in data["rank"]]
            for method in a.fit:
                times = service(data, method)
                for limit in a.limit:
                    for cap, floor, budget, target in cases():
                        values = aggregate(
                            [
                                worker(
                                    ops,
                                    rows,
                                    times,
                                    release,
                                    limit,
                                    cap,
                                    floor,
                                    budget,
                                    target,
                                )
                                for rows in workers
                            ]
                        )
                        row = dict(
                            name=name,
                            model=release,
                            fit=method,
                            limit=limit,
                            cap=cap,
                            floor=floor,
                            budget=budget,
                            target=target,
                            n=sum(map(len, workers)),
                            missing=int(data["missing"]),
                            **{
                                k: round(float(v), 6) if v is not None else ""
                                for k, v in values.items()
                            },
                        )
                        if out is None:
                            out = csv.DictWriter(
                                sys.stdout, fieldnames=list(row), lineterminator="\n"
                            )
                            out.writeheader()
                        out.writerow(row)
                sys.stdout.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    w = p.add_subparsers(dest="action", required=True)
    z = w.add_parser("prepare")
    for f in ("stable", "routes", "out"):
        z.add_argument(f, type=Path)
    z.add_argument("names", nargs="+")
    z = w.add_parser("replay")
    z.add_argument("source", type=Path)
    z.add_argument("inputs", type=Path, nargs="+")
    z.add_argument("--clocks", type=Path)
    z.add_argument("--fit", nargs="+", default=["empirical", "linear"])
    z.add_argument("--release", nargs="+", default=["continuous", "first"])
    z.add_argument("--limit", nargs="+", type=int, default=[5, 12])
    a = p.parse_args()
    if a.action == "replay":
        run(a)
    else:
        for name in a.names:
            prepare(a.stable, a.routes, a.out, name)
