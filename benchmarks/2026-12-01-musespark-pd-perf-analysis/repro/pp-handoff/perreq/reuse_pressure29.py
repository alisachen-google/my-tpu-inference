"""Pair long-idle turns with their immediate preceding turn, then measure
intervening demand. Use request starts as a workload proxy. Request lengths
do not measure unique memory usage or hardware transfers.
"""

import argparse
import bisect
import itertools
import statistics as st

from paired_recency import history


def rows(path):
    turns, prior = history(path)
    order = sorted(turns.values())
    stamps = [t.start for t in order]

    def prefix(field):
        return list(itertools.accumulate((getattr(t, field) for t in order), initial=0))

    prompt, fresh = prefix("prompt"), prefix("new")
    result = {}
    for key, (prev, idle) in prior.items():
        t = turns[key]
        lo = bisect.bisect_right(stamps, t.start - idle)
        hi = bisect.bisect_left(stamps, t.start)
        if t.start - idle < stamps[0]:
            continue
        result[key] = (
            prev,
            t.output,
            idle,
            hi - lo,
            (prompt[hi] - prompt[lo]) / 1e6,
            (fresh[hi] - fresh[lo]) / 1e6,
            t.new,
            t.ttft,
            t.prompt,
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left")
    p.add_argument("right")
    p.add_argument("--seconds", type=float, default=120)
    args = p.parse_args()
    a, b = (rows(path) for path in (args.left, args.right))
    pairs = [
        (a[k], b[k])
        for k in a.keys() & b.keys()
        if a[k][:2] == b[k][:2] and min(a[k][2], b[k][2]) >= args.seconds
    ]
    print(
        "pairs | L,R means for idle, starts, prompt M, fresh M, new, TTFT, input | new L-R | n above 65536 L,R"
    )

    def show(label, samples):
        if not samples:
            return
        print(
            label,
            len(samples),
            "|",
            *(
                f"{st.mean(x[i] for x in group):.2f}"
                for i in range(2, 9)
                for group in zip(*samples)
            ),
            "|",
            sum(x[6] - y[6] for x, y in samples),
            "|",
            *(sum(x[6] > 65536 for x in z) for z in zip(*samples)),
        )

    show("all", pairs)
    show(
        "more starts and longer idle on right",
        [(x, y) for x, y in pairs if x[2] <= y[2] and x[3] <= y[3]],
    )
    show(
        "at least as much demand on right",
        [(x, y) for x, y in pairs if x[4] <= y[4] and x[5] <= y[5]],
    )
    for pct in [10, 20, 40]:
        show(
            f"starts and idle within {pct}%",
            [
                (x, y)
                for x, y in pairs
                if all(
                    max(x[i], y[i]) <= min(x[i], y[i]) * (1 + pct / 100) for i in [2, 3]
                )
            ],
        )
    for low, high in [(120, 240), (240, 600), (600, 1e6)]:
        show(
            f"{low}..{high}",
            [
                (x, y)
                for x, y in pairs
                if low <= min(x[2], y[2]) and max(x[2], y[2]) < high
            ],
        )


if __name__ == "__main__":
    main()
