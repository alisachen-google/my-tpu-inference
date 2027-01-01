"""Where are potential arrivals while a decoder has vacant rows?

Priority allocation only bounds overlap. Each observed vacant row-second
is assigned once, latest pipeline point first, without claiming a blocker.
The same work might still wait for a transfer or be in the running set.
"""

from pathlib import Path
import argparse
import csv
import sys
import numpy as np
from pp_prefill_demand import queue, cover


def classify(x, g, ages, cap, age=0.5, trim=60, guard=0.25):
    seen = ages[:, 0] >= 0
    short = x[:, 7] - x[:, 9] - x[:, 10] < 4096
    known = (
        seen
        & (x[:, 3] <= ages[:, 2])
        & (ages[:, 2] <= ages[:, 5])
        & (ages[:, 5] <= x[:, 5])
    )
    if not (age > 0 and trim >= 0 and guard >= 0 and cap > 0):
        raise ValueError("bad timing or cap")
    a = x[:, 1].min() + trim
    b = x[:, 5].max() - trim
    if a >= b:
        raise ValueError("no interior")
    first = ages[:, 2]
    last = ages[:, 5]
    stable = np.maximum(x[:, 3], first - guard)
    early = np.minimum(x[:, 5], last + guard)
    span = np.unique(
        np.concatenate(
            (
                [a, b],
                x[:, 1:6].ravel(),
                first,
                last,
                stable,
                early,
                *(v[:, 0] for v in g),
                *(v[:, 0] + age for v in g),
            )
        )
    )
    span = span[(span >= a) & (span <= b)]
    dt = np.diff(span)
    t = span[:-1] + dt / 2
    queues = [queue(q, t, age) for q in g]
    valid = queues[0][0] & queues[1][0]
    bins = []
    for d in (0, 1):

        def over(lo, hi, mask=known):
            pick = (x[:, 0] == d) & mask
            return cover(lo[pick], hi[pick], t)

        bins.append(
            dict(
                in_wire=over(last, x[:, 5]),
                in_wire_long=over(early, x[:, 5]),
                forward=over(first, last),
                forward_short=over(first, last, known & short),
                forward_long=over(first, last, known & ~short),
                forward_single=over(first, last, known & (ages[:, 0] == ages[:, 1])),
                forward_many=over(first, last, known & (ages[:, 0] != ages[:, 1])),
                pending=over(x[:, 3], first),
                wait_short=over(x[:, 3], stable, known & short),
                wait_long=over(x[:, 3], stable, known & ~short),
                early=over(x[:, 1], x[:, 3], np.ones(len(x), bool)),
                unknown=over(x[:, 3], x[:, 5], ~known),
            )
        )
    for d in (0, 1):
        z, u = bins[d], bins[1 - d]
        running, _, tr, ready = queues[d][1]
        other, _, _, waiting = queues[1 - d][1]
        if np.any((running > cap) & valid):
            raise ValueError("bad gauge")
        under = np.maximum(0, cap - running) * valid
        hungry = under * (tr > 0) * (ready == 0)

        def mass(rate):
            return round(float(dt @ rate), 5)

        result = dict(
            rows=int(np.sum(x[:, 0] == d)),
            matched=int(np.sum((x[:, 0] == d) & known)),
            short=int(np.sum((x[:, 0] == d) & known & short)),
            cap=cap,
            rank=d,
            age=age,
            guard=guard,
            covered=mass(valid * cap),
            vacant=mass(under),
            hungry=mass(hungry),
        )
        remaining = hungry
        for field in ("in_wire", "forward", "pending", "unknown", "early"):
            target = np.minimum(remaining, z[field])
            result["latest_" + field] = mass(target)
            remaining = remaining - target
        result["unseen"] = mass(remaining)
        assert np.all(remaining >= 0)

        def add(field, condition):
            result[field] = mass(hungry * condition)

        for k, w in z.items():
            add("with_" + k, w > 0)
        add(
            "alone_wire", (z["in_wire"] > 0) & (z["pending"] == 0) & (z["forward"] == 0)
        )
        add("only_short", (z["wait_short"] > 0) & (z["wait_long"] == 0))
        add("only_long", (z["wait_short"] == 0) & (z["wait_long"] > 0))
        add("both_long_short", (z["wait_short"] > 0) & (z["wait_long"] > 0))
        add("unissued", (z["forward"] == 0) & (z["in_wire"] == 0) & (z["pending"] > 0))
        mixed = z["wait_short"] + z["wait_long"] > 0
        peer = u["wait_short"] + u["wait_long"] > 0
        add("any_pick", mixed & peer)
        add("opposite_ready", mixed & peer & (waiting > 0))
        add("opposite_full", mixed & peer & ((waiting > 0) | (other >= cap)))
        add(
            "opposite_full_short",
            (z["wait_short"] > 0) & peer & ((waiting > 0) | (other >= cap)),
        )
        add(
            "peer_long",
            (z["wait_long"] > 0)
            & (u["wait_long"] > 0)
            & ((waiting > 0) | (other >= cap)),
        )
        no_wait = ~mixed
        add("none_forward", no_wait & (z["forward"] > 0))
        add("none_wire", no_wait & (z["forward"] == 0) & (z["in_wire"] > 0))
        add("none_multi", no_wait & (z["forward_many"] > 0))
        add("any_multi_no_wire", (z["forward_many"] > 0) & (z["in_wire"] == 0))
        yield result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--trim", type=float, default=60)
    ap.add_argument("--age", nargs="+", type=float, default=[0.5])
    ap.add_argument("--guard", nargs="+", type=float, default=[0.25])
    args = ap.parse_args()
    w = None
    for f in args.paths:
        with np.load(f) as z:
            x = z["x"]
            g = [z["q0"], z["q1"]]
            ages = z["ages"]
        (cap,) = {int(y[:, 1].max()) for y in g}
        for age in args.age:
            for guard in args.guard:
                for r in classify(x, g, ages, cap, age, args.trim, guard):
                    row = dict(name=f.name.split(".")[0], **r)
                    if not w:
                        w = csv.DictWriter(
                            sys.stdout, fieldnames=list(row), lineterminator="\n"
                        )
                        w.writeheader()
                    w.writerow(row)
        sys.stdout.flush()
