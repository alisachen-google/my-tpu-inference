"""Conservative bounds for time in a host category exposed in matched device intervals.

The most recent host spans are exact to rounding. For older spans we only know
the per-launch totals. Distribute their admissible range over the uncovered
parts of that host period, allowing 0.05 ms rounding per category plus 0.01 ms.
Only count the intersection with device time, never whole host periods.
"""

import gzip
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from loop_gaps29 import rows
from spanreader29 import intersection, records


def intervals(name, src):
    with gzip.open(src, "rb") as f:
        events = list(records(f))
    with gzip.open(src, "rb") as f:
        logs = [
            dict(
                x.split("=", 1) for x in l.split(b" PPFORM launch ")[1].decode().split()
            )
            for l in f
            if b" PP0 " in l[:72] and b" PPFORM launch " in l
        ]
    assert len(events) == len(logs)
    steps = [s.split() for s in Path(name + ".steps").read_text().splitlines()]
    pairs = [(int(s[1]), int(s[2])) for s in steps]
    full = [(e["bs"], e["new"]) for e in events]
    (pos,) = [
        i
        for i in range(len(full) - len(pairs) + 1)
        if full[i : i + 6] == pairs[:6] and full[i : i + len(pairs)] == pairs
    ]
    dev = list(rows(name))
    assert len(dev) + 1 == len(pairs)
    print(
        "timed launches/empty/queue mismatches",
        len(pairs),
        sum(e["empty"] for e in events[pos : pos + len(pairs)]),
        sum(int(x["q"]) != int(y[5]) for x, y in zip(logs[pos:], steps)),
    )
    # Include nearest guard records because dispatch can lead a device by several iterations
    period = []
    for i in range(max(1, pos - 60), min(pos + len(pairs) + 64, len(logs))):
        h = events[i]
        a = events[i - 1]["wall"]
        b = h["wall"]
        if b <= a:
            continue
        assert abs(h["residual"]) < 150
        x = logs[i]
        cats = {k: round(float(x[k]) * 1000) for k in list(x)[list(x).index("form") :]}
        assert abs(sum(cats.values()) - b + a) <= 60 * len(cats) + 100
        segs = [(max(a, s), t, k) for s, t, k in h["spans"] if t > max(s, a)]
        ends = [t for s, t, k in segs]
        cov = intersection(a, b, segs, ends)
        for k, v in cats.items():
            assert cov[k] <= v + 65
        period.append((a, b, segs, ends, cats, cov, x))
    return dev, period


def run(name, src):
    dev, period = intervals(name, src)
    print(
        "service and gap s", *[round(sum(d[k] for d in dev), 3) for k in ["svc", "gap"]]
    )
    ends = [e[1] for e in period]
    # Endpoints are snapshots, not proof that the same state held inside.
    snap = Counter()
    for d in dev:
        a, b = [round(d[k] * 1e6) for k in ("begin", "end")]
        if a >= b:
            continue
        for i in range(bisect_right(ends, a), len(period)):
            t, u, _, _, _, _, x = period[i]
            if t >= b:
                break
            if i == 0:
                raise ValueError("need earlier host logs")
            prv = period[i - 1][-1]
            overlap = min(b, u) - max(a, t)
            snap["total"] += overlap
            if int(prv["q"]) == 0 == int(x["q"]):
                snap["both-q-empty"] += overlap
            if int(prv["q"]) > 0 and int(x["q"]) > 0:
                snap["both-q-nonempty"] += overlap
            if int(prv["infl"]) == 13 == int(x["infl"]):
                snap["both-13"] += overlap
            if int(x["infl"]) == 1:
                snap["next-1"] += overlap
    print("launch boundaries s", {k: round(v / 1e6, 4) for k, v in snap.items()})
    for state in ["all", "queued", "queue_empty", "queued_after", "queued_before"]:
        used = defaultdict(Counter)
        q = Counter()
        for d in dev:
            work = d["queue"] or d["todo"]
            if (state.startswith("queued") and not work) or (
                state == "queue_empty" and work
            ):
                continue
            a, b = [round(d[k] * 1e6) for k in ("begin", "end")]
            if state == "queued_after":
                a += round(1e6 * d["tail"])
            if state == "queued_before":
                b = a + round(1e6 * d["tail"])
            if a >= b:
                continue
            count = 0
            for i in range(bisect_right(ends, a), len(period)):
                t, u, segs, tail, cats, cov, x = period[i]
                if t >= b:
                    break
                hit = intersection(max(a, t), min(b, u), segs, tail)
                used[i].update(hit)
                q[int(x["q"]) > 0] += sum(hit.values())
                count += sum(hit.values())
            assert count == b - a, (count, b - a)
        low = Counter()
        high = Counter()
        for i, hit in used.items():
            t, u, _, _, cats, cov, x = period[i]
            unk = hit["unknown_us"]
            unassigned = cov["unknown_us"] - unk
            assert unassigned >= 0
            for k, v in cats.items():
                possible = max(0, v - cov[k])
                low[k] += hit[k] + max(0, possible - unassigned - 65)
                high[k] += hit[k] + min(unk, possible + 65)
        total = sum(q.values())
        assert sum(low.values()) <= total <= sum(high.values())
        print(
            state,
            round(total / 1e6, 3),
            "q_on_host",
            round(q[True] / 1e6, 3),
            [
                (k, round(low[k] / 1e6, 3), round(v / 1e6, 3))
                for k, v in high.most_common()
                if v > 0.15e6
            ],
        )


if __name__ == "__main__":
    run(*sys.argv[1:])
