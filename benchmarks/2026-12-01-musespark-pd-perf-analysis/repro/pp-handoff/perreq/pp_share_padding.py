"""Return page-aligned slack to the active sequence in observed mixed PP
steps. Keep every observed co-runner and the compiled token bucket fixed.
One step at a time, not a counterfactual throughput prediction.
"""

import sys
import csv
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
from sglang_tpu.pp_chunks import StepCostModel

PAGE = 256
BUDGET = 8192
QUANTUM = 1024


def ceil(w, u=PAGE):
    return ((w + u - 1) // u) * u


def model(r):
    buckets = list(range(QUANTUM, BUDGET + 1, QUANTUM))
    return StepCostModel(
        buckets,
        dict(zip(buckets, r["ladder"])),
        float(r["slope"]),
        300.0,
        QUANTUM,
        (327932, 64, 512),
        True,
    )


def records(r):
    b = r["x"]
    rows = defaultdict(list)
    holders = defaultdict(dict)
    for i, p, w, j in r["owners"].tolist():
        rows[i].append((p, w, j))
        if j > 0:
            holders[j][i] = (p, w)
    return b, rows, holders


def fits(cost, p, w, other, lim):
    if sum(ceil(wi) for pi, wi, ji in other) + w > BUDGET:
        return False
    schedule = cost.pairs(w, p)
    if schedule > cost.schedule[0]:
        return False
    t, tw, t2 = w, w * p, w * w
    for pi, wi, ji in other:
        if cost.chunk(pi, wi, t, tw, t2, lim, schedule) < wi:
            return False
        t += wi
        tw += pi * wi
        t2 += wi * wi
        schedule += cost.pairs(wi, pi)
    return schedule <= cost.schedule[0]


def timing(cost, p, w, other):
    t = ceil(w + sum(wi for pi, wi, ji in other), QUANTUM)
    return cost.step_ms(
        t,
        p * w + sum(pi * wi for pi, wi, ji in other),
        w * w + sum(wi * wi for pi, wi, ji in other),
    )


def options(cost, p, w, other, remaining):
    t = w + sum(wi for pi, wi, ji in other)
    bucket = ceil(t, QUANTUM)
    alone = cost.chunk(p, remaining, 0, 0.0, 0.0, BUDGET, 0)
    endcap = min(alone - w, remaining - w - 1, bucket - t)
    for delta in range((endcap // PAGE) * PAGE, 0, -PAGE):
        if timing(cost, p, w + delta, other) > cost.target_ms:
            continue
        if not fits(cost, p, w + delta, other, bucket):
            continue
        yield delta


def screen(n, r, write=None):
    cost = model(r)
    b, rows, holders = records(r)
    sums = defaultdict(Counter)
    for j, blocks in holders.items():
        end = max(p + w for p, w in blocks.values())
        for i, (p, w) in blocks.items():
            if i - 1 not in blocks or i + 1 not in blocks or b[i, 1] < 2:
                continue
            assert p == sum(blocks[i - 1]) and p + w == blocks[i + 1][0]
            other = sorted((pi, wi, ji) for pi, wi, ji in rows[i] if ji != j)
            assert w % QUANTUM == 0 and p % PAGE == 0
            t = w + sum(v[1] for v in other)
            assert t == b[i, 2]
            if t > BUDGET or ceil(t, QUANTUM) != b[i, 9]:
                raise ValueError((t, b[i, 9]))
            remain = end - p
            delta = next(options(cost, p, w, other, remain), 0)
            extra = timing(cost, p, w + delta, other) - timing(cost, p, w, other)
            target = timing(cost, p, w, other)
            drop = ceil(int(b[i + 1, 2]), QUANTUM) - ceil(
                int(b[i + 1, 2]) - min(delta, blocks[i + 1][1]), QUANTUM
            )
            start, more = blocks[i + 1]
            # Approximate one-step transfer of work. Keep next co-runners.
            fast = bool(
                delta
                and more > delta
                and drop
                and ceil(int(b[i + 1, 2]), QUANTUM) == int(b[i + 1, 9])
            )
            cut = int(b[i + 1, 9])
            refund = (cost.linear_ms[cut] - cost.linear_ms[cut - drop]) if fast else 0.0
            certain = (
                remain >= 8 * BUDGET
                and cost.chunk(p, remain, 0, 0.0, 0.0, BUDGET, 0) > w
            )
            groups = [
                "all",
                "pair" if len(other) == 1 else "many",
                "saturated" if certain else "other",
            ]
            if p >= 131072:
                groups.append("deep")
            if p < 65536:
                groups.append("light")
            for key in groups:
                s = sums[key]
                s.update(
                    n=1,
                    pad=int(b[i, 9]) - t,
                    wall=float(b[i, 10]),
                    alone=int(cost.chunk(p, remain, 0, 0.0, 0.0, BUDGET, 0) <= w),
                    positive=int(delta > 0),
                    extra=delta,
                    qcost=extra,
                    baseline=target,
                    next_smaller=int(fast),
                    one_step_refund=float(refund),
                    physical=int(w),
                    mixed=int(t),
                )
            if write is not None and delta:
                write.writerow(
                    (
                        n,
                        i,
                        p,
                        w,
                        remain,
                        delta,
                        t,
                        ceil(t, QUANTUM),
                        int(certain),
                        len(other),
                        int(b[i, 5]),
                        int(b[i, 6]),
                        int(b[i, 7]),
                        *[v for pi, wi, ji in other for v in (pi, wi)],
                    )
                )
    for group, s in sums.items():
        yield dict(run=n, group=group, **{k: round(v, 5) for k, v in s.items()})


if __name__ == "__main__":
    base = Path(sys.argv[1])
    with Path(sys.argv[2]).open("w") as f:
        cases = csv.writer(f, lineterminator="\n")
        w = None
        for n in sys.argv[3:]:
            for row in screen(n, dict(np.load(base / (n + ".rows.npz"))), cases):
                if w is None:
                    w = csv.DictWriter(
                        sys.stdout, fieldnames=list(row), lineterminator="\n"
                    )
                    w.writeheader()
                w.writerow(row)
