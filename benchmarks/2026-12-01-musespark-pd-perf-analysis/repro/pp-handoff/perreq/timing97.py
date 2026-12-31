"""Pressure from early admission and the SWA hold boundary in a fixed trace.

This is a diagnostic only. A future token time is not available to the
scheduler. Delaying admission or separating the FULL/SWA hold boundary
may require real changes in handshake and prefill scheduling.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
from output_tail72 import extend, client_lengths, replay
from tree66 import CAP


def intervals(client):
    lookup = {}
    with client.open() as f:
        for line in f:
            r = json.loads(line)
            d = r["metadata"]
            if d["benchmark_phase"] != "profiling" or d.get("was_cancelled"):
                continue
            t = d["request_start_ns"] / 1e9 * 1e6
            tt = (r["metrics"].get("time_to_first_token") or {}).get("value")
            assert tt is not None and tt >= 0 and t not in lookup
            lookup[t] = min(d["request_end_ns"] / 1e9 * 1e6, t + 1000 * tt)
    return lookup


def read(index, client):
    raw = json.loads(index.read_bytes())
    f = intervals(client)
    lengths = client_lengths(client)
    result = []
    for g in raw:
        sizes, rows = extend(g, lengths)
        first = [f[i[0]] for i in g[1]]
        assert all(
            s - 1 <= t <= e + 1 for t, (s, e, *_) in zip(first, rows, strict=True)
        )
        result.append((sizes, rows, first))
    return result


def condition(group, *, lead=None, extend_full=False, preserve=False):
    sizes, rows, first = group
    starts = [r[0] for r in rows]
    if lead is not None:
        assert lead >= 0
        starts = [max(r[0], t - 1e6 * lead) for r, t in zip(rows, first, strict=True)]
        if preserve:
            # Latest feasible starts without delaying any later original admission.
            order = sorted(range(len(rows)), key=lambda i: (rows[i][0], i))
            for i, j in zip(order[-2::-1], order[:0:-1]):
                starts[i] = min(starts[i], starts[j])
            # Equal original order is kept with a stable order for all ties.
    changed = []
    for k, ((s, e, lim, total, prompt, actual, path, bounds), begin) in enumerate(
        zip(rows, starts, strict=True)
    ):
        assert s <= begin <= e and begin <= first[k] + 1
        changed.append(
            (
                begin,
                e,
                prompt if extend_full else lim,
                total,
                prompt,
                actual,
                path,
                bounds,
            )
        )
    if preserve:
        changed = [
            r
            for _, r in sorted(
                zip([(row[0], i) for i, row in enumerate(rows)], changed)
            )
        ]
    return sizes, changed


def run(data, capacity, **kw):
    stats = Counter()
    for group in data:
        stats.update(replay(condition(group, **kw), capacity, "minus"))
    return stats


def detail(data):
    tr = []
    for sizes, rows, first in data:
        for (s, e, lim, total, prompt, _, path, _), ft in zip(rows, first):
            boundary = sum(sizes[z] for z in path[lim:prompt])
            tr.append([max(ft - s, 0) / 1e6, total, boundary])
    a = np.array(tr)
    return dict(
        count=len(a),
        lead=np.percentile(a[:, 0], [50, 90, 99]).round(3).tolist(),
        within_window_max_pages=int(a[:, 2].sum()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("client", type=Path)
    p.add_argument("--cap", type=int, nargs="+", default=[CAP])
    args = p.parse_args()
    data = read(args.index, args.client)
    print(detail(data), flush=True)
    for cap in args.cap:
        ref = run(data, cap)
        scenarios = [("base", {}), ("full_boundary", dict(extend_full=True))]
        for lead in (30, 10, 5, 1, 0):
            for preserve in (True, False):
                scenarios.append(
                    (
                        f"{'fixed' if preserve else 'free'}-{lead}",
                        dict(lead=lead, preserve=preserve),
                    )
                )
        for name, conf in scenarios:
            s = run(data, cap, **conf) if conf else ref
            print(
                cap,
                name,
                s["incoming"],
                s["large"],
                s["overcommit"],
                round((s["incoming"] / ref["incoming"] - 1) * 100, 3),
                flush=True,
            )


if __name__ == "__main__":
    main()
