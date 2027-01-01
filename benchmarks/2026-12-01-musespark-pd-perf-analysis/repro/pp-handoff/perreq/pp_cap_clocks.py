"""Join deidentified client, PP and D clocks for cap sensitivity analyses.
Use request first time and logged decision time to verify every join.
No session IDs or text are written to disk.
"""

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from phase_tail30 import route_index
from pp_route_bracket import bounded_routes
from target_mix import extract, p90


def collect(n, base, devices, mass):
    source = Path("perreq") / (n + ".jsonl")
    routes = bounded_routes(
        source, devices / "routes" / n / "router.log", include_time=True
    )
    lookup = route_index(devices / "routes" / n)
    ts, omitted = extract(source)
    assert not omitted
    z = dict(np.load(base / (n + ".ext.npz")))
    x = z["x"]
    ages = z["ages"]
    ok = np.load(mass / (n + ".edge.mass.npz"))["valid"]
    idx = defaultdict(list)
    for k, row in enumerate(x):
        idx[int(round(row[1] * 1000))].append(k)
    pairs = set()
    out = []
    sessions = {}
    missing = Counter()
    for key, t in sorted(ts.items(), key=lambda v: v[1].start):
        ft = t.start + t.ttft
        if t.start not in routes:
            missing["noside"] += 1
            continue
        r = routes[t.start]
        rank = lookup[r["decision"]]
        at = r["decision_ns"] / 1.0e9
        match = [
            j
            for j in idx[int(round(at * 1000))]
            if abs(ft - x[j, 5]) <= 1e-4 and rank == x[j, 0]
        ]
        assert len(match) <= 1
        pp, valid, fw, end = (-1.0, 0, -1, -1)
        if match:
            j = match[0]
            assert j not in pairs
            pairs.add(j)
            missing["diff" + str(int(t.prompt - x[j, 7]))] += 1
            fw, end = ages[j, :2]
            if ok[j]:
                pp = ages[j, 5]
                valid = 1
        sid = sessions.setdefault(key[0], len(sessions))
        out.append(
            [
                rank,
                t.start,
                at,
                ft,
                t.end,
                t.prompt,
                t.output,
                t.new,
                t.rate,
                t.chunks,
                pp,
                valid,
                fw,
                end,
                sid,
            ]
        )
    y = np.array(out)
    print(
        n,
        len(ts),
        len(y),
        "pp",
        len(pairs),
        len(x),
        "rated",
        np.sum(y[:, 8] > 0),
        "p90",
        round(p90(list(ts.values())), 2),
        "sessions",
        len(sessions),
        missing.most_common(4),
        flush=True,
    )
    return y


if __name__ == "__main__":
    base, devices, mass, out = map(Path, sys.argv[1:5])
    for n in sys.argv[5:]:
        y = collect(n, base, devices, mass)
        np.save(out / (n + ".clients.npy"), y)
