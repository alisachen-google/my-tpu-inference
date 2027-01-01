"""Evaluate local PP ordering while keeping observed batches and chains intact.

A dependency screen, not a scheduler. The online system chooses requests before
batch construction. Replay knows batch composition and approximate costs of
already formed work. No observed device duration is used for choosing work.
"""

import csv
import sys
from pathlib import Path

import numpy as np
from pp_credit_exposure import events

from pp_serve_pipeline import inputs, pieces


def partition(r, y, known):
    x = r["x"]
    o = r["owners"].astype(int)
    own = {}
    lengths = np.zeros(len(x), dtype=int)
    ops = np.zeros(len(x))
    for i, p, w, k in o:
        if k:
            own.setdefault(k, []).append(i)
        lengths[i] += w
        ops[i] += w * (p + 0.5 * w)
    lock = np.zeros(len(x) + 1, dtype=int)

    def chain(a, b):
        assert 0 <= a <= b < len(x)
        lock[a + 1] += 1
        lock[b + 1] -= 1

    for v in own.values():
        chain(min(v), max(v))
    for a, b in y[y[:, 11] == 1, 12:14].astype(int):
        chain(a, b)
    cost = r["ladder"][(x[:, 9] / 1024).astype(int) - 1] + float(r["slope"]) * ops
    stable = known & (lengths == x[:, 2])
    cost[~stable] = np.nan
    edges = np.flatnonzero(lock.cumsum() == 0)
    assert edges[0] == 0 and edges[-1] == len(x)
    return edges, stable, cost


def schedule(v, boot, edges, stable, cost, width, load, rule, span, shortcut=False):
    end, work, gap = pieces(v, boot)
    assert 12 <= width <= 32
    assert rule in {"ref", "closest", "short", "long", "far"}
    seed = edges[np.searchsorted(edges, 32)]
    # Remaining unexplained delays can be reduced together, never inferred
    # from future row lengths. Demand-ready clocks are equal for all policies.
    step = work if shortcut else work + gap
    due = boot / load
    assert np.all(step[seed:] > 0)
    size = len(v)
    times = end.copy()
    chain_ok = np.array([np.all(stable[a:b]) for a, b in zip(edges[:-1], edges[1:])])
    starts = edges[:-1].tolist()
    stops = edges[1:].tolist()
    starts_arr = np.flatnonzero(edges[:-1] >= seed)
    i = seed
    moved = eligible = distance = 0
    prev = seed - 1
    delta = 0.0

    def stride(head):
        return max(times[i - 1, 0], times[i - width, 7], due[head])

    def estimate(k):
        return cost[starts[k]]

    def score(k):
        if rule == "closest":
            return abs(estimate(k) - cost[prev])
        if rule == "far":
            return -abs(estimate(k) - cost[prev])
        if rule == "short":
            return estimate(k)
        return -estimate(k)

    trace = np.arange(size)
    for base in range(0, len(starts_arr), span):
        blocks = starts_arr[base : base + span].tolist()
        while blocks:
            k = blocks[0]
            gate = stride(starts[k])
            options = []
            if chain_ok[k] and np.isfinite(cost[prev]):
                for j in blocks:
                    if not chain_ok[j] or stops[j] - starts[k] > span:
                        break
                    if due[starts[j]] <= gate:
                        options.append(j)
            if len(options) > 1:
                eligible += 1
                if rule != "ref":
                    k = min(options, key=score)
            blocks.remove(k)
            for a in range(starts[k], stops[k]):
                trace[i] = a
                moved += int(a != i)
                distance = max(distance, abs(i - a))
                if np.isfinite(cost[prev] + cost[a]):
                    delta += abs(cost[a] - cost[prev])
                u = max(gate, stride(a)) if a == starts[k] else stride(a)
                for d in range(8):
                    u = max(u, times[i - 1, d]) + step[a, d]
                    times[i, d] = u
                prev = a
                i += 1
    assert i == size and np.array_equal(np.sort(trace), np.arange(size))
    if rule == "ref":
        assert moved == 0 and distance == 0
        if load == 1 and width == 12 and not shortcut:
            np.testing.assert_allclose(times, end, atol=1.0e-5, rtol=0)
    # Every moved chain can move by fewer than the chosen number of batches.
    assert distance < span
    return dict(
        chains=len(starts_arr),
        eligible=eligible,
        moved=moved,
        max_shift=distance,
        total_variation_ms=delta,
        finish_s=times[-1, 7],
    )


def main():
    stages, mass, rows, clients = map(Path, sys.argv[1:5])
    wr = None
    for n in sys.argv[5:]:
        v, b, unknown = inputs(stages, mass, rows, clients, n)
        y = np.load(clients / (n + ".clients.npy"))
        r = dict(np.load(rows / (n + ".rows.npz")))
        d = np.load(stages / "strict" / (n + ".ext.npz"))
        valid = np.load(mass / (n + ".edge.mass.npz"))["valid"]
        day = int(y[:, 1].min() // 86400) * 86400
        raw = np.load(stages / (n + ".stages.npz"))["v"]
        good, *_ = events(raw, d["x"], d["ages"], r, valid, day)
        assert unknown == sum(~good)
        edges, stable, cost = partition(r, y, good)
        for load, width, ideal in (
            (1.0, 12, False),
            (1.5, 12, False),
            (1.5, 16, False),
            (1.0e6, 12, True),
        ):
            for count in (4, 16, 64):
                for rule in ("ref", "short", "long", "closest", "far"):
                    m = schedule(
                        v, b, edges, stable, cost, width, load, rule, count, ideal
                    )
                    row = dict(
                        run=n,
                        load=load,
                        window=width,
                        device_only=int(ideal),
                        span=count,
                        rule=rule,
                        **m,
                    )
                    if wr is None:
                        wr = csv.DictWriter(
                            sys.stdout, fieldnames=list(row), lineterminator="\n"
                        )
                        wr.writeheader()
                    wr.writerow(
                        {
                            k: round(u, 7) if isinstance(u, (float, np.floating)) else u
                            for k, u in row.items()
                        }
                    )
                sys.stdout.flush()


if __name__ == "__main__":
    main()
