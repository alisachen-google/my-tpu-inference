from collections import Counter
import csv
import re
import json
from pathlib import Path
from pp_route_bracket import bounded_routes
from pp_pilot_windows import events, stats

names = ["ex02-ra12x-1", "ex02-rb12x-1"]
xs = {}
beg = {}
rows = []
for n in names:
    paths = Path("logs499", n)
    p = Path("perreq", n + ".jsonl")
    xs[n] = events(p)
    m = json.loads((paths / "check.json").read_text())["score"]
    r = next(paths.rglob("router.log"))
    (ns,) = re.findall(
        r"phase_kind='profiling', .*?start_ns=(\d{18,19})",
        next(paths.rglob("benchmark.log")).read_text(),
    )
    beg[n] = int(ns)
    routes = bounded_routes(p, r, include_time=True)
    routes = {x[0] / 1e9: routes[x[0] / 1e9] for x in xs[n]}
    assert len(xs[n]) == len(routes)
    c = Counter()
    for j in routes.values():
        first = j["policy"] == "fallback_no_affinity"
        c[j["policy"]] += 1
        if first:
            ref = j["sampled_references"]
            if len(ref) == 2:
                c["both"] += 1
                c["tie"] += ref[0][1] == ref[1][1]
                c["higher"] += j["load"] > min(v for k, v in ref) + 1e-9
            else:
                c["single"] += 1
    dur = float(m["benchmark_duration_s"])
    full = stats(xs[n], dur, 12)
    for k, v in [
        ("p90", "p90_interactivity_tok_s"),
        ("total", "token_throughput_per_chip"),
        ("output", "output_throughput_per_chip"),
        ("ttft_ms", "mean_ttft_ms"),
    ]:
        assert abs(full[k] - float(m[v])) < 0.02, (k, full[k], m[v])
    print(n, dict(c), full)
    rows.append(dict(name=n, scope="full", seconds=dur, **full, **dict(c)))
lo = max(beg.values())
hi = min(beg.values()) + 1200 * 10**9
for k, key in ((1, "completion"), (0, "arrival")):
    for n in names:
        chunk = [x for x in xs[n] if lo <= x[k] < hi]
        assert hi > lo
        row = dict(
            name=n,
            scope=key,
            seconds=(hi - lo) / 1e9,
            **stats(chunk, (hi - lo) / 1e9, 12),
        )
        print(row)
        rows.append(row)
for i in range(0, len(rows), 2):
    print(
        rows[i]["scope"],
        {
            k: round((rows[i + 1][k] / rows[i][k] - 1) * 100, 3)
            for k in ("total", "output", "p90", "ttft_ms")
        },
    )
with open("PP8_READY_GAP_JAN02.csv", "w") as f:
    w = csv.DictWriter(
        f,
        fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
        lineterminator="\n",
    )
    w.writeheader()
    w.writerows(rows)
