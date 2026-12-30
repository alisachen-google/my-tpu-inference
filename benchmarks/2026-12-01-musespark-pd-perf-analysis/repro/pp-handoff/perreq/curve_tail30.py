"""Associate measured interactivity with overlapping users on each decode worker.

Use from an archive with perreq/NAME.jsonl, stall/NAME.digest.json and
EVENTS/NAME/router.log. The routing join follows turn_eviction. Count every
complete client generation interval, even if it has no interactivity
measurement. Intervals include client/network timing. Concurrent streams are
an observational proxy for batch size and prompt totals can count shared
prefixes more than once. Do not interpret as an admission replay.
"""

import argparse
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from target_mix import extract, p90
from turn_eviction import routes


def overlap(rows):
    edges = []
    for i, q in rows.items():
        if q.end > q.start + q.ttft:
            edges.extend([(q.start + q.ttft, 1, i), (q.end, -1, i)])
    live = {}
    before = {}
    last = 0
    total = defaultdict(Counter)
    for t, kind, i in sorted(edges):
        if live and last < t:
            dt = t - last
            kv = sum(x.prompt for x in live.values())
            for j in live:
                s = total[j]
                s["area"] += dt
                s["rows"] += dt * len(live)
                s["tokens"] += dt * kv
                s["single"] += dt * (len(live) == 1)
                s["maxrows"] = max(s["maxrows"], len(live))
        last = t
        if kind < 0:
            del live[i]
        else:
            before[i] = len(live)
            for j in live:
                total[j]["joins"] += 1
            live[i] = rows[i]
    assert not live
    return {
        i: (
            before[i],
            s["rows"] / s["area"],
            s["tokens"] / s["area"],
            s["single"] / s["area"],
            s["joins"],
            s["maxrows"],
        )
        for i, s in total.items()
    }


def data(path, folder):
    turns, omit = extract(path)
    if omit:
        raise ValueError(omit)
    mapping = routes(path, folder / "router.log")
    by_d = defaultdict(dict)
    for i, q in enumerate(turns.values()):
        d = mapping.get(q.start)
        if d:
            by_d[d["decision"]][i] = q
    measurements = []
    for w, rows in enumerate(by_d.values()):
        details = overlap(rows)
        for i, q in rows.items():
            if q.rate <= 0 or i not in details:
                continue
            before, mean, tokens, single, joins, peak = details[i]
            assert mean >= 0.999999
            measurements.append(
                (
                    q.rate,
                    mean,
                    tokens,
                    q.prompt,
                    q.output,
                    before,
                    joins,
                    peak,
                    w,
                    single,
                )
            )
    return turns, measurements


def report(n, target, ev):
    digest = json.loads(Path("stall", n + ".digest.json").read_text())
    turns, measurements = data(Path("perreq", n + ".jsonl"), ev / n)
    assert abs(p90(list(turns.values())) - digest["p90"]) < 0.011
    count = sum(q.rate > 0 for q in turns.values())
    bad = sum(0 < q.rate < target for q in turns.values())
    print(
        n,
        "target",
        target,
        "rated",
        count,
        "matched",
        len(measurements),
        "below",
        bad,
        "excess",
        bad - int(count / 10),
        "client",
        digest["p90"],
    )
    buckets = defaultdict(list)
    for r in measurements:
        speed, mean, tokens, prompt, output, before, joins, peak, w, single = r
        buckets["rows", int(mean + 0.5)].append(r)
        buckets["initial", before + 1].append(r)
        buckets["output", 0 if output < 64 else 1 if output < 512 else 2].append(r)
        buckets["worker", w].append(r)
        buckets["tokens", int(tokens / 250000)].append(r)
        buckets["joins", min(5, joins)].append(r)
        buckets["prompt", int(prompt / 64000)].append(r)
    for (label, index), part in sorted(buckets.items()):
        rates = [item[0] for item in part]
        if len(rates) < 10:
            continue
        lo = st.quantiles(rates, n=10, method="inclusive")[0]
        print(
            label,
            index,
            len(rates),
            sum(0 < v < target for v in rates),
            round(lo, 1),
            round(st.median(rates), 1),
            round(st.mean(v[1] for v in part), 2),
            round(st.mean(v[2] for v in part)),
            round(st.mean(v[4] for v in part)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("events", type=Path)
    p.add_argument("target", type=int)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    for name in args.names:
        report(name, args.target, args.events)
