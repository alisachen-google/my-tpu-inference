"""Relate successful transfers to actual admission diagnostics.
Join by the PP0 clock and uniquely resolvable owner edges. Emit totals only.
"""

import sys
from collections import defaultdict, Counter
import csv
from pathlib import Path
import numpy as np
from pp_landed_recheck import events
from pp_recall_overlap import raw


def one(n, compact, clock, stages, diag, steps, mass, episodes=None):
    z = np.load(stages / "strict" / (n + ".ext.npz"))
    valid = np.load(mass / (n + ".edge.mass.npz"))["valid"]
    x, a = z["x"], z["ages"]
    ts = events(clock / (n + ".cri"))
    index = {(r[4], int(r[7]), int(r[9] + r[10])): i for i, r in enumerate(x)}
    assert len(index) == len(x)
    owner = set(
        (int(i), int(p), int(w))
        for i, p, w, j in np.load(steps / (n + ".rows.npz"))["owners"]
        if j > 0
    )
    request = Counter(
        (int(a[k, 0]), int(y[7]), int(y[9] + y[10]))
        for k, y in enumerate(x)
        if a[k, 0] >= 0
    )
    q = defaultdict(list)
    for i, w, t, f, h, l, p, need in np.load(diag / (n + ".diag.npy")).tolist():
        assert (i, p, w) in owner and t == p + need
        if need >= 4096:
            q[i, t, p].append((w, f, h, l))
    g = defaultdict(Counter)
    for r, v in raw(compact / (n + ".compact")).items():
        if (
            any(
                len(v.get(k, [])) != 1
                for k in (
                    "recall_eval",
                    "recall_done",
                    "recall_landed",
                    "bootstrap",
                    "admit",
                    "recall_offer",
                    "recall_decision",
                )
            )
            or v["recall_done"][0].get("pulled") != "1"
        ):
            continue
        times = ts.get(r, {})
        ks = ["recall_decision", "recall_done", "bootstrap", "admit"]
        if any(len(times.get(k, [])) != 1 for k in ks) or any(
            times[u][0] > times[w][0] for u, w in zip(ks, ks[1:])
        ):
            continue
        ev, b, ad = (v[k][0] for k in ("recall_eval", "bootstrap", "admit"))
        if (
            ad["sid"] != b["sid"]
            or ad["sid"] != ev["sid"]
            or ad["prompt"] != b["prompt"]
        ):
            continue
        p = int(ad["device"]) + int(ad["host"])
        t = int(ad["prompt"])
        off = int(ev["offered"])
        assert int(v["recall_done"][0]["pages"]) * 256 == off
        boot = int(b["device"]) + int(b["host"])
        end = times["admit"][0]
        c = g["inserted" if int(b["recalled"]) else "unmarked"]
        c.update(
            n=1,
            amount=off,
            cached=int(p >= off),
            gain=int(boot < off <= p),
            flat_host=int(boot < off <= p and b["host"] == ad["host"]),
        )
        k = index.get((end, t, p))
        if k is None or not valid[k]:
            continue
        if episodes is not None:
            assert k not in episodes
            assert times["bootstrap"][0] == x[k, 3]
            episodes[k] = [
                times["recall_decision"][0],
                times["recall_done"][0],
                int(b["recalled"]),
                0,
            ]
        c.update(strict=1, strict_tokens=off)
        i = int(a[k, 0])
        matches = q.get((i, t, p), [])
        if len(matches) != 1 or request[i, t, p] != 1:
            continue
        w, f, h, l = matches[0]
        if f < p:
            continue
        assert 0 <= l <= p and h >= 0
        c.update(
            aligned=1,
            aligned_tokens=off,
            aligned_ms=round(1000 * float(v["recall_landed"][0]["took"])),
        )
        hidden = max(0, l - h)
        closes = p - hidden < off <= p
        if episodes is not None:
            episodes[k][3] = int(
                boot == p - hidden
                and h == int(b["host"]) == int(ad["host"])
                and closes
                and f == p
            )
        c.update(
            hidden=int(hidden > 0),
            hidden_tokens=hidden,
            closes=int(closes),
            closes_tokens=off * int(closes),
            closes_ms=int(closes) * round(1000 * float(v["recall_landed"][0]["took"])),
            identical=int(boot == p - hidden and closes),
            same_full_host=int(h == int(b["host"]) == int(ad["host"]) and closes),
            stable=int(
                boot == p - hidden and h == int(b["host"]) == int(ad["host"]) and closes
            ),
            gap_free=int(
                boot == p - hidden
                and h == int(b["host"]) == int(ad["host"])
                and f == p
                and closes
            ),
        )
    return [
        dict(
            name=n,
            marker=k,
            **{
                f: c[f]
                for f in "n amount cached gain flat_host strict strict_tokens aligned aligned_tokens aligned_ms hidden hidden_tokens closes closes_tokens closes_ms identical same_full_host stable gap_free".split()
            },
        )
        for k, c in sorted(g.items())
    ]


if __name__ == "__main__":
    writer = None
    for n in sys.argv[7:]:
        for x in one(n, *map(Path, sys.argv[1:7])):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, list(x), lineterminator="\n")
                writer.writeheader()
            writer.writerow(x)
