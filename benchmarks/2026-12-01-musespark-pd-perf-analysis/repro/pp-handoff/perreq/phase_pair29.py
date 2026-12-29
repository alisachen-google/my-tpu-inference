"""Compare time to D metadata and later waits for matching client turns.

Run from the export root. The router logs and stage events are in
ex29-final-events/<run>/. Intervals partition client-observed TTFT. The
estimate uses event-second midpoints with clipping and each second edge
for sensitivity. Bootstrap conversation clusters, preserving turn weights.
"""

import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from target_mix import extract

from turn_eviction import events, routes
from vacancy29 import ledger, recover


def intervals(name):
    f = Path(name + ".r28")
    d = Path("ex29-final-events", name)
    turns, _ = extract(f)
    rooms, _, _ = events(d)
    routes_by_time = routes(f, d / "router.log")
    routes_by_time.update(recover(f, d, turns, routes_by_time, rooms))
    matched = ledger(turns, routes_by_time, rooms)
    rows = {}
    losses = []
    mismatch = 0
    for key, q in turns.items():
        _, r = matched[q.start]
        if not r:
            continue
        o, b, a = [r[k] for k in ("store_offer", "bootstrap", "admit")]
        if "-" not in (b["device"], b["host"]):

            def hit(x):
                return int(x["device"]) + int(x["host"])

            losses.append((hit(b) - hit(a), q.new))
            mismatch += int(hit(a) != q.prompt - q.new)

        def breakdown(edge):
            stages = [
                max(0, min(q.ttft, t["time"] + edge - q.start)) for t in (o, b, a)
            ]
            t0, t1, t2 = stages
            assert 0 <= t0 <= t1 <= t2 <= q.ttft
            return (t0, t1 - t0, t2 - t1, q.ttft - t2, q.ttft, q.new)

        rows[key] = tuple(breakdown(e) for e in (0, 0.5, 1))
    print(
        name,
        "with events, losses, lost, gains, gained, >=64K losses, >=64K new with >=64K loss, client disagreements",
        len(losses),
        sum(v > 0 for v, n in losses),
        sum(max(v, 0) for v, n in losses),
        sum(v < 0 for v, n in losses),
        sum(max(-v, 0) for v, n in losses),
        sum(v >= 65536 for v, n in losses),
        sum(v >= 65536 and n >= 65536 for v, n in losses),
        mismatch,
    )
    return turns, rows


def contrast(left, right):
    a, x = intervals(left)
    b, y = intervals(right)
    keys = sorted(
        (k for k in x.keys() & y.keys() if a[k].output == b[k].output), key=repr
    )
    groups = defaultdict(list)
    for k in keys:
        groups[k[0]].append(k)
    print("paired turns, conversations", len(keys), len(groups))
    means = []
    for j in range(3):
        print("event second offset", j / 2)
        left_mean, right_mean = [
            list(map(fmean, zip(*(table[k][j] for k in keys)))) for table in (x, y)
        ]
        means.append((left_mean, right_mean))
        print("base", *[round(v, 4) for v in left_mean])
        print("change", *[round(v, 4) for v in right_mean])
        print("difference", *[round(v - u, 4) for u, v in zip(left_mean, right_mean)])
    print(
        "pre-offer extreme differences",
        round(means[0][1][0] - means[2][0][0], 4),
        round(means[2][1][0] - means[0][0][0], 4),
    )
    table = []
    for group in groups.values():
        delta = [[v - u for u, v in zip(x[k][1], y[k][1])] for k in group]
        table.append([len(group), *map(sum, zip(*delta))])
    rng = random.Random(29)
    samples = []
    for _ in range(4000):
        n, *sums = map(sum, zip(*rng.choices(table, k=len(table))))
        samples.append([v / n for v in sums])
    for label, vals in zip(
        (
            "pre-offer",
            "offer-bootstrap",
            "bootstrap-checkpoint",
            "post",
            "total",
            "fresh",
        ),
        zip(*samples),
    ):
        vals = sorted(vals)
        print(label, "95% cluster interval", round(vals[99], 4), round(vals[3899], 4))


if __name__ == "__main__":
    if len(sys.argv) == 2:
        intervals(sys.argv[1])
    else:
        contrast(*sys.argv[1:])
