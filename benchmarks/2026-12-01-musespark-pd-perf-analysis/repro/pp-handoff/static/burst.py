"""Describe streaming overlap and sampled TP0 decode activity by reuse pattern."""

import datetime as dt
import gzip
import re
import sys
from pathlib import Path
from statistics import mean, median

import metrics as m

names = sys.argv[1:]


def batch(n):
    with gzip.open(Path("stall", n + ".decode.gz"), "rb") as f:
        for raw in f:
            if (
                b"Decode batch" not in raw
                or b" TP0 " not in raw[:45]
                or raw[:3] != b"[20"
            ):
                continue
            q = raw.decode(errors="replace")

            def val(k, q=q):
                return float(re.search(re.escape(k) + r": ([\d.]+)", q)[1])

            try:
                t = (
                    dt.datetime.fromisoformat(q[1:20])
                    .replace(tzinfo=dt.UTC)
                    .timestamp()
                )
                row = [
                    val(k)
                    for k in (
                        "#running-req",
                        "accept len",
                        "#transfer-req",
                        "#prealloc-req",
                        "#queue-req",
                    )
                ]
            except (TypeError, ValueError):
                continue
            yield t, row


def overlap(rows):
    spans = [
        (r["start"] + r["ttft"], r["start"] + r["ttft"] + r["span"])
        for r in rows
        if r["span"] > 0
    ]
    avg = [
        sum(max(0, min(b, d) - max(a, c)) for c, d in spans) / (b - a) for a, b in spans
    ]
    return (
        mean(avg),
        median(avg),
        max(sum(x <= a < y for x, y in spans) for a, b in spans),
        max(x[0] for x in spans) - min(x[0] for x in spans),
    )


def describe(n):
    data = m.load(n)
    m.validate(data, m.groups["repeat"])
    samples = list(batch(n))
    for tag, phases in [
        ("growth", ["long2", "long4", "long6"]),
        ("fork", ["long3", "long5"]),
    ]:
        spans = [overlap(list(data[p]["rows"].values())) for p in phases]
        windows = [(data[p]["begin"]["epoch"], data[p]["end"]["epoch"]) for p in phases]
        batches = [
            v
            for t, v in samples
            if v[0] and any(lo <= t and t + 1 <= hi for lo, hi in windows)
        ]
        print(
            n,
            tag,
            "overlap med peak first-spread",
            *[round(mean(s), 3) for s in zip(*spans, strict=True)],
            "full-second TP0 sample count, running, acc, transfer, prealloc, queued",
            len(batches),
            *[round(mean(s), 3) for s in zip(*batches, strict=True)],
        )


for n in names:
    describe(n)
