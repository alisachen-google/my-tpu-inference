"""D vacancies overlapping successful PP0 recalls. All timing is observational.
No raw prompts or IDs are printed. Seconds on CRI clocks, not kernel clocks.
"""

import csv
import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
from pp_prefill_demand import queue, cover
from pp_recall_overlap import raw


def match(n, compact, clock, track):
    z = np.load(track / (n + ".ext.npz"))
    x = z["x"]
    a = z["ages"]
    g = [z["q0"], z["q1"]]
    index = {(r[4], int(r[7]), int(r[9] + r[10])): i for i, r in enumerate(x)}
    assert len(index) == len(x)
    clocks = defaultdict(dict)
    with (clock / (n + ".cri")).open() as f:
        for line in f:
            key, k, ts, _, m = json.loads(line)
            if k not in ("admit", "bootstrap", "recall_decision", "recall_done"):
                continue
            if k == "recall_decision" and m["decision"] != "pull":
                continue
            c = clocks[key]
            c[k] = ts if k not in c else 0.0
    cut = np.zeros((len(x), 6))
    for key, r in raw(compact / (n + ".compact")).items():
        c = clocks.get(key)
        if not c or len(c) != 4 or min(c.values()) == 0:
            continue
        if not all(
            len(r[k]) == 1
            for k in (
                "recall_eval",
                "recall_decision",
                "recall_landed",
                "recall_done",
                "bootstrap",
                "admit",
            )
        ):
            continue
        if (
            r["recall_done"][0]["pulled"] != "1"
            or r["recall_decision"][0]["decision"] != "pull"
        ):
            continue
        h = r["admit"][0]
        t = r["recall_eval"][0]
        if h["sid"] != t["sid"]:
            continue
        i = index.get((c["admit"], int(h["prompt"]), int(h["device"]) + int(h["host"])))
        if i is None or a[i, 0] < 0:
            continue
        assert (
            c["bootstrap"] == x[i, 3]
            and int(t["offered"]) == int(r["recall_decision"][0]["pages"]) * 256
        )
        times = [
            x[i, 1],
            x[i, 2],
            c["recall_decision"],
            c["recall_done"],
            x[i, 3],
            x[i, 4],
            x[i, 5],
        ]
        if min(np.diff(times)) < 0:
            continue
        assert not cut[i, 0]
        cut[i] = [
            times[2],
            times[3],
            int(t["device"]),
            int(t["host"]),
            int(t["offered"]),
            float(r["recall_landed"][0]["took"]),
        ]
    return x, a, g, cut


def summarize(n, x, a, g, cut, age, trim=60):
    landed = cut[:, 0] > 0
    mask0 = cut[:, 2] + cut[:, 3] > 0
    part = landed & mask0
    steps = [x[:, 1], x[:, 2], cut[:, 0], cut[:, 1], x[:, 3], x[:, 4], x[:, 5]]
    start, end = x[:, 1].min() + trim, x[:, 5].max() - trim
    span = np.unique(
        np.concatenate(
            (
                [start, end],
                *steps,
                a[:, 2],
                a[:, 5],
                *(v[:, 0] for v in g),
                *(v[:, 0] + age for v in g),
            )
        )
    )
    span = span[(span >= start) & (span <= end)]
    dt = np.diff(span)
    t = span[:-1] + dt / 2
    qs = [queue(v, t, age) for v in g]
    valid = qs[0][0] & qs[1][0]
    (cap,) = {int(v[:, 1].max()) for v in g}
    assert cap > 0 and all(not np.any(valid & (q[1][0] > cap)) for q in qs)
    demand = []
    known = (
        (a[:, 0] >= 0)
        & (x[:, 3] <= a[:, 2])
        & (a[:, 2] <= a[:, 5])
        & (a[:, 5] <= x[:, 5])
    )
    for d in (0, 1):
        running, _, tr, ready = qs[d][1]
        hungry = dt * valid * (cap - running) * (tr > 0) * (ready == 0)
        rank = x[:, 0] == d
        downstream = cover(x[rank, 3], x[rank, 5], t) > 0
        demand.append((rank, hungry, hungry * ~downstream))
    for group, pick in (("all", landed), ("some", part), ("none", landed & ~mask0)):
        for phase, lo, hi in zip(
            (
                "route_offer",
                "offer_decision",
                "decision_done",
                "done_boot",
                "boot_admit",
                "admit_token",
                "decode_offer_boot",
                "route_token",
                "boot_first",
                "first_final",
                "final_token",
            ),
            [*steps[:-1], x[:, 2], x[:, 1], x[:, 3], a[:, 2], a[:, 5]],
            [*steps[1:], x[:, 3], x[:, 5], a[:, 2], a[:, 5], x[:, 5]],
        ):
            ok = (
                pick & known
                if phase in ("boot_first", "first_final", "final_token")
                else pick
            )
            if not np.any(ok):
                continue
            delta = (hi - lo)[ok]
            assert delta.min() >= 0
            hunger = solo = 0.0
            for rank, hungry, isolated in demand:
                hit = ok & rank
                active = cover(lo[hit], hi[hit], t) > 0
                hunger += float(hungry @ active)
                solo += float(isolated @ active)
            yield dict(
                run=n,
                group=group,
                age=age,
                phase=phase,
                n=int(ok.sum()),
                total_s=round(float(delta.sum()), 5),
                p50=round(float(np.median(delta)), 6),
                p90=round(float(np.quantile(delta, 0.9)), 6),
                vacant_s=round(hunger, 5),
                latest_early_s=round(solo, 5),
                denom_s=round(sum(float(u.sum()) for _, u, _ in demand), 5),
                cap=cap,
            )


if __name__ == "__main__":
    compact, clock, track = map(Path, sys.argv[1:4])
    w = None
    for n in sys.argv[4:]:
        factors = match(n, compact, clock, track)
        for age in (0.25, 0.5, 1.0):
            for row in summarize(n, *factors, age):
                if w is None:
                    w = csv.DictWriter(
                        sys.stdout, fieldnames=list(row), lineterminator="\n"
                    )
                    w.writeheader()
                w.writerow(row)
