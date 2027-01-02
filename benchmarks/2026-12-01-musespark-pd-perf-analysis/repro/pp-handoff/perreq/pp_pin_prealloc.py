"""Screen decode routing for preallocation asymmetry on PP8.

Use the latest TP0 sample strictly before each dispatch, from every D.
The logged preallocation depth includes the handshake and is an upper
bound on prealloc_ready. The soft threshold is applied to recorded
scores only. Neither pending leases nor all guardrails are observable.
These are retrospective subsets of the observed data, not speedups.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from pp_pilot_windows import events
from pp_room_phases import events as markers
from pp_route_bracket import bounded_routes


def observations(name, d):
    prof = Path("perreq", name + ".jsonl")
    (log,) = Path("logs499", name).rglob("router.log")
    rooms = markers(Path("ratios", name + ".cri"))
    routes = bounded_routes(prof, log, include_time=True)
    side = {}
    linked = []
    for start, _, prompt, out, ms, _ in events(prof):
        entry = routes.get(start / 1e9)
        if not entry:
            continue
        stamp = entry["decision_ns"] / 1e9
        v = rooms[str(entry["room"])].get("store_offer")
        if not v or not start / 1e9 <= stamp <= v[0] <= start / 1e9 + ms / 1000:
            continue
        i = int(v[2]["ordinal"])
        assert side.setdefault(entry["decision"], i) == i
        linked.append((entry, stamp, i, v[0] - stamp, ms / 1000, prompt, out))
    assert set(side.values()) == set(range(d))
    gauges = np.loadtxt(Path("ratios", name + ".qq"), dtype=np.int64)
    workers = [gauges[gauges[:, 0] == i] for i in range(d)]
    assert all(len(t) and np.all(t[1:, 1] >= t[:-1, 1]) for t in workers)
    sample = []
    for decision, stamp, i, wait, ttft, prompt, out in linked:
        refs = {side[k]: v for k, v in decision["sampled_references"]}
        if len(refs) != d:
            continue
        now = round(stamp * 1e6)
        ix = [np.searchsorted(w[:, 1], now) - 1 for w in workers]
        if min(ix) < 0:
            continue
        recent = np.array([w[k] for w, k in zip(workers, ix)])
        age = (now - recent[:, 1]).max() / 1000
        run, pre, ready = recent[:, [2, 4, 7]].T
        low = min(refs.values())
        peers = [
            k
            for k, score in refs.items()
            if k != i
            and not (score >= 1e6 and score > 1.25 * low and score - low >= 5e5)
        ]
        gap = pre[i] - min([pre[k] for k in peers] + [pre[i]])
        unblocked = [k for k in peers if not pre[k] and run[k] <= run[i]]
        free = any(not ready[k] for k in unblocked)
        lighter = any(ready[k] <= ready[i] for k in unblocked)
        fresh = decision["policy"] == "fallback_no_affinity"
        sample.append(
            [
                age,
                fresh,
                pre[i],
                gap,
                bool(unblocked),
                free,
                lighter,
                wait,
                ttft,
                prompt,
                out,
            ]
        )
    return np.array(sample), len(linked)


def cohorts(name, d):
    x, links = observations(name, d)
    age, first, pre, gap, unblocked, free, lighter, wait, ttft, prompt, out = x.T
    for limit in (500, 1000):
        for label, select in [("all", first >= 0), ("first", first > 0)]:
            keep = (age <= limit) & select
            for group, test in [
                ("sampled", first >= 0),
                ("empty", pre == 0),
                ("backlog4", pre >= 4),
                ("gap4", gap >= 4),
                ("gap4_empty_peer", (gap >= 4) & (unblocked > 0)),
                ("gap4_peer_no_larger_queue", (gap >= 4) & (lighter > 0)),
                ("gap4_empty_peer_no_wait", (gap >= 4) & (free > 0)),
            ]:
                used = keep & test
                yield dict(
                    name=name,
                    D=d,
                    linked=links,
                    age_ms=limit,
                    scope=label,
                    condition=group,
                    n=int(used.sum()),
                    route_offer_s=round(wait[used].mean(), 5) if used.any() else None,
                    route_offer_p90_s=round(np.quantile(wait[used], 0.9), 5)
                    if used.any()
                    else None,
                    ttft_s=round(ttft[used].mean(), 5) if used.any() else None,
                    prompt=int(prompt[used].sum()),
                    output=int(out[used].sum()),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    p.add_argument("--decodes", type=int, default=2)
    a = p.parse_args()
    with a.out.open("w") as f:
        w = None
        for row in cohorts(a.name, a.decodes):
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                w.writeheader()
            w.writerow(row)
