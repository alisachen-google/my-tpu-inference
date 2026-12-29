"""Summarize prefill service on the eight TPU tracks of each four-chip worker.

The mean duration over tracks is a worker-equivalent measure of device work.
For PP the sum is a lower bound on sequential per-step latency, and the
largest stage mean is the lower bound on average launch spacing from stage
service alone. Do not treat those definitions as interchangeable.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def pp(fn):
    for line in Path(fn).read_text().splitlines():
        x = line.split()
        yield dict(
            t=float(x[0]),
            rows=int(x[1]),
            new=int(x[2]),
            prefix=int(x[3]),
            host=int(x[4]),
            bucket=int(x[9]),
            ms=list(map(float, x[12:20])),
            kind=x[10],
            inferred=int(x[11]),
        )


def label(row):
    if row["rows"] != 1:
        return "multi"
    return "known" if row["prefix"] else "unknown"


def stats(rows):
    assert rows and all(len(r["ms"]) == 8 for r in rows)
    vals = [sum(v) for v in zip(*(x["ms"] for x in rows))]
    new = sum(x["new"] for x in rows)
    return (
        len(rows),
        new,
        sum(x["prefix"] for x in rows),
        sum(x["host"] for x in rows),
        sum(x["bucket"] for x in rows),
        *map(
            lambda v: round(v, 3),
            [
                fmean(vals) / 1000,
                max(vals) / 1000,
                fmean(vals) * 1000 / new,
                max(vals) * 1000 / new,
                100 * new / sum(x["bucket"] for x in rows),
            ],
        ),
    )


def grouped(rows, which, nstep, ctxstep, host, strict):
    g = defaultdict(list)
    for v in rows:
        if label(v) != which and which != "all":
            continue
        assert v["new"] >= 1
        g[
            (
                v["rows"],
                (v["new"] - 1) // nstep,
                v["prefix"] // ctxstep,
                bool(v["host"]) if host else None,
                v["bucket"] if strict else None,
            )
        ].append(v)
    return g


def matched(a, b, which, nstep, ctxstep, host=False, strict=False):
    g, h = [grouped(rows, which, nstep, ctxstep, host, strict) for rows in (a, b)]
    keys = g.keys() & h.keys()
    w = {k: min(len(g[k]), len(h[k])) for k in keys}
    sw = sum(w.values())
    if not sw:
        return None

    def agg(x):
        def mean(f):
            return sum(m * fmean(f(v) for v in x[k]) for k, m in w.items()) / sw

        means = [mean(lambda v: v["ms"][i]) for i in range(8)]
        avg = fmean(means)
        new = mean(lambda v: v["new"])
        return [
            new,
            mean(lambda v: v["prefix"]),
            mean(lambda v: v["bucket"]),
            avg,
            max(means),
            mean(lambda v: max(v["ms"])),
            mean(lambda v: v["span_ms"]),
            *(mean(lambda v: v.get(k, 0)) for k in ("previous", "late", "dependency")),
            1000 * avg / new,
        ]

    u, v = map(agg, (g, h))
    return sw, *[round(t, 3) for t in u + v + [100 * (v[-1] / u[-1] - 1)]]


if __name__ == "__main__":
    uni = json.loads(Path(sys.argv[1]).read_text())
    for row in uni:
        row["span_ms"] = row["wall_span"]
    print(
        "n new cached host padded mean_s slowest_s work_us_per_token slowest_us_per_token fill_pct"
    )
    for path in sys.argv[2:]:
        from trip29 import measure

        assert path.endswith(".steps")
        durations, fail = measure(path[:-6])
        steps = list(pp(path))
        assert len(durations) == len(steps) and not fail
        for row, t in zip(steps, durations):
            assert (row["new"], row["rows"]) == (t[4], t[3])
            row["previous"] = t[12]
            row["late"] = t[13]
            row["dependency"] = t[14] + t[15]
            assert abs(t[10] + sum(t[12:16]) - (t[9] - t[11])) < 0.005
            row["span_ms"] = t[9] - t[11]  # First stage start through last stage end
        print(path, stats(steps))
        lo, hi = steps[0]["t"], steps[-1]["t"]
        subset = [q for q in uni if lo <= q["t"] <= hi]
        if not subset:
            continue
        print("unified in window", stats(subset))
        print(
            "pair count | new prefix padded avg_ms max_mean_ms mean_max_ms span_ms predecessor_ms late_ms other_dependency_ms us/token (AGG then PP) | work delta %"
        )
        for k in ["known", "multi", "all"]:
            for n, c, y, z in [
                (128, 8192, True, True),
                (128, 8192, True, False),
                (256, 16384, False, True),
            ]:
                print(k, n, c, y, z, matched(subset, steps, k, n, c, y, z))
    print("unified full profile", stats(uni))
