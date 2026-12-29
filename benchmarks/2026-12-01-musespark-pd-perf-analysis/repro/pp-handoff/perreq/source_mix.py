"""Describe AgentX workload composition using only aggregate client metrics.

Run with two CHIPS,SECONDS,PROFILE arguments. Pass auto for seconds to use
the interval from first request to last response. Each side uses the entire
timed run, including successful replies without measurable interactivity.
A source shared by the two replays may reach a different set of turns.
Counts and intermediate rates are diagnostic only. The script never prints
an identifier from the replay.
"""

import argparse
from collections import Counter
from statistics import fmean

from target_mix import extract


def read(arg):
    chips, duration, path = arg.split(",", 2)
    turns, omitted = extract(path)
    if not turns or int(chips) <= 0:
        raise ValueError("Expected completed turns and a positive serving chip count")
    span = max(t.end for t in turns.values()) - min(t.start for t in turns.values())
    seconds = span if duration == "auto" else float(duration)
    if seconds <= 0 or abs(seconds - span) > 5:
        raise ValueError("Mismatch between serving interval and measured time")
    if any(not k[2] for k in turns):
        raise ValueError("Missing source trace key")
    print("omitted", dict(omitted))
    return turns, seconds * int(chips)


def describe(tag, rows, keys):
    if not keys:
        print(tag, 0)
        return
    print(
        tag,
        len(keys),
        len({k[2] for k in keys}),
        len({k[0] for k in keys}),
        sum(k[1] == 0 for k in keys),
        sum(k[4] > 0 for k in keys),
        *[
            round(fmean(getattr(rows[k], field) for k in keys), 2)
            for field in ("total", "new", "output")
        ],
    )


def compare(first, second):
    a, b = first[0], second[0]
    shared = {k[2] for k in a} & {k[2] for k in b}
    same = {k for k in a.keys() & b.keys() if a[k].output == b[k].output}
    # Pick the most frequent shared source on B. Use the same source on A.
    freq = Counter(k[2] for k in b if k[2] in shared)
    heavy = min(freq, key=lambda z: (-freq[z], z)) if freq else None
    print("group turns sources conversations initial child total/t new/t output/t")
    for label, (rows, service) in zip(("A", "B"), (first, second)):
        common = {k for k in rows if k[2] in shared}
        describe(label + "-all", rows, rows)
        describe(label + "-shared-source", rows, common)
        describe(label + "-other-source", rows, rows.keys() - common)
        describe(label + "-shared-turn-equal-output", rows, same)
        describe(
            label + "-most-frequent-shared-on-B",
            rows,
            {k for k in common if k[2] == heavy},
        )
        for level in sorted({k[4] for k in rows}):
            describe(f"{label}-depth-{level}", rows, {k for k in rows if k[4] == level})
        print(
            label,
            "per chip-second, requests, total, new input, output",
            round(len(rows) / service, 5),
            *[
                round(sum(getattr(t, attr) for t in rows.values()) / service, 2)
                for attr in ("total", "new", "output")
            ],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a")
    parser.add_argument("b")
    args = parser.parse_args()
    compare(read(args.a), read(args.b))
