"""Match observed PP-side remote offers to clients. Private numeric rows only.
Offer sizes and prefix hand-off counts are in logical pages. Order is by
client start, as used by pp_touch_index.arrange. No room IDs are written.
"""

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pp_recall_overlap import raw
from pp_recall_slots import match
from pp_room_phases import events
from pp_touch_index import trace


def observe(n, compact, clock, stages, mass, clients):
    x, a, _, cut = match(n, compact, clock, stages / "strict")
    merged = events(clock / (n + ".cri"))
    y, at, steps = trace(stages, mass, clients, n)
    valid = np.load(mass / (n + ".edge.mass.npz"))["valid"]
    index = {(r[4], int(r[7]), int(r[9] + r[10])): i for i, r in enumerate(x)}
    assert len(index) == len(x)
    pos = defaultdict(list)
    for j in np.flatnonzero(y[:, 11] == 1):
        pos[int(y[j, 0]), int(y[j, 12]), int(y[j, 13])].append(j)
    dest = {}
    rows = np.zeros((len(y), 7), np.int64)
    for i in np.flatnonzero(valid):
        opts = pos[int(x[i, 0]), int(a[i, 0]), int(a[i, 1])]
        (j,) = [
            j
            for j in opts
            if abs(y[j, 3] - x[i, 5]) < 1.0e-4 and abs(y[j, 2] - x[i, 1]) < 0.0011
        ]
        assert (
            j not in dest.values()
            and y[j, 5] == x[i, 7]
            and int(steps[j, 4]) == int(a[i, 0])
        )
        dest[i] = j
        rows[j, 2:] = [
            1,
            int(x[i, 9]) // 256,
            int(x[i, 10]) // 256,
            int(a[i, 0]),
            int(a[i, 1]),
        ]
    nall = Counter()
    for key, r in raw(compact / (n + ".compact")).items():
        if not all(
            len(r.get(k, ())) == 1
            for k in ("recall_offer", "recall_decision", "admit", "bootstrap")
        ):
            continue
        t = merged.get(key, {})
        if not t.get("admit"):
            continue
        ad = r["admit"][0]
        i = index.get(
            (t["admit"][0], int(ad["prompt"]), int(ad["device"]) + int(ad["host"]))
        )
        if i not in dest:
            continue
        j = dest[i]
        offer = int(r["recall_offer"][0]["pages"])
        w = int(r["recall_offer"][0]["swa_pages"])
        dec = r["recall_decision"][0]["decision"]
        if dec not in ("pull", "held", "filtered"):
            continue
        if dec == "pull" and cut[i, 0] <= 0:
            continue
        assert rows[j, 0] == 0 and offer > 0 and offer * 256 < int(ad["prompt"])
        assert w == min(8, offer)
        if dec == "pull":
            assert int(cut[i, 4]) == offer * 256
        rows[j, 0:2] = [offer, {"pull": 1, "held": 2, "filtered": 3}[dec]]
        nall[dec] += 1
    assert sum(rows[:, 1] == 1) == sum((cut[:, 0] > 0) & valid)
    print(
        n,
        len(rows),
        sum(valid),
        dict(nall),
        rows[(rows[:, 1] == 1), 0].sum(),
        flush=True,
    )
    np.save(n + ".offers.npy", rows, allow_pickle=False)


if __name__ == "__main__":
    for n in sys.argv[6:]:
        observe(n, *map(Path, sys.argv[1:6]))
