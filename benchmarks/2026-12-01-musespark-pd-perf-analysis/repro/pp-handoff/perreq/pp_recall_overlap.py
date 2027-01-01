"""Screen for redundant FULL reads. Only PP0 sees this trace.
Never treat the cache after a recall as evidence of the state before it.
"""

import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pp_room_phases import events


def raw(path):
    by_room = defaultdict(lambda: defaultdict(list))
    key = re.compile(r"([a-z_]+)=([^ ,\r\n]+)")
    with path.open() as f:
        for line in f:
            p = dict(key.findall(line[line.index("ev=") :]))
            by_room[p.pop("room")][p.pop("ev")].append(p)
    return by_room


def one(n, compact, clock, track):
    c = Counter()
    merged = events(clock / (n + ".cri"))
    z = np.load(track / (n + ".ext.npz"))
    x, a = z["x"], z["ages"]
    index = {}
    for i in np.flatnonzero(a[:, 0] >= 0):
        k = x[i, 4], int(x[i, 7]), int(x[i, 9] + x[i, 10])
        index[k] = i if k not in index else None
    data = []
    for key, r in raw(compact / (n + ".compact")).items():
        if not r["recall_decision"]:
            continue
        decision = r["recall_decision"][-1]
        c[decision["decision"]] += 1
        offer = int(decision["pages"]) * 256
        if decision["decision"] != "pull":
            continue
        if not all(
            len(r[k]) == 1 for k in ("recall_eval", "recall_decision", "recall_offer")
        ):
            c["ambiguous"] += 1
            continue
        (e,) = r["recall_eval"]
        assert offer == int(e["offered"])
        assert offer == int(r["recall_offer"][0]["pages"]) * 256
        de, he = int(e["device"]), int(e["host"])
        own = de + he
        c["logical"] += offer
        if not all(
            len(r[k]) == 1
            for k in ("recall_landed", "recall_done", "bootstrap", "admit")
        ):
            c["incomplete"] += 1
            continue
        if r["recall_done"][0]["pulled"] != "1":
            c["failed"] += 1
            continue
        ad, b = r["admit"][0], r["bootstrap"][0]
        c["landed"] += 1
        assert b["sid"] == ad["sid"] == e["sid"]
        assert b["prompt"] == ad["prompt"]
        assert int(r["recall_landed"][0]["pages"]) * 256 == offer
        db, hb = int(b["device"]), int(b["host"])
        da, ha = int(ad["device"]), int(ad["host"])
        took = float(r["recall_landed"][0]["took"])
        assert 0 <= own <= offer and took >= 0
        t = merged.get(key, {})
        j = None
        if t.get("admit"):
            j = index.get((t["admit"][0], int(ad["prompt"]), da + ha))
        if j is not None:
            assert int(a[j, 6]) == db + hb and int(a[j, 8]) == int(b["recalled"])
        c["timed"] += int(j is not None)
        stable = de == db and he == hb
        data.append((de, he, offer, took, db + hb, da + ha, db, hb, da, ha, j, stable))
    return c, data, x, a


def rows(n, data, x, a):
    result = {}

    def add(key):
        if key not in result:
            result[key] = Counter()
        t = result[key]
        t["n"] += 1
        t["tokens"] += offer
        t["overlap"] += de + he
        t["host"] += he
        t["read_s"] += took
        t["after_below"] += int(boot < offer)
        t["end_below"] += int(total < offer)
        t["gain"] += max(0, total - de - he)
        if j is not None:
            t["timed"] += 1
            t["to_boot_s"] += x[j, 3] - x[j, 1]
            t["boot_to_first_s"] += a[j, 2] - x[j, 3]
            t["toward_ttft_s"] += x[j, 5] - x[j, 1]

    for de, he, offer, took, boot, total, db, hb, da, ha, j, stable in data:
        add("landed")
        if de + he > 0:
            add("any")
        if he > 0:
            add("host")
        if de > 0:
            add("device")
        if de + he == 0:
            add("none")
        if total < offer:
            add("below")
        if boot < offer and total >= offer:
            add("rose")
        if he > 0 and de + he < offer and total >= offer:
            add("host_covered_at_end")
            if de == 0 and he == ha and da > 0:
                add("same_host_end")
                if stable:
                    add("same_host_all")
        if he == 0 and de == 0 and ha == 0 and da >= offer:
            add("no_host_end")
            if stable:
                add("no_host_all")
    for key, counts in result.items():
        yield dict(
            run=n,
            group=key,
            **{
                k: round(float(counts[k]), 5) if k.endswith("_s") else int(counts[k])
                for k in "n tokens overlap host read_s after_below end_below gain timed to_boot_s boot_to_first_s toward_ttft_s".split()
            },
        )


if __name__ == "__main__":
    compact, clock, track = map(Path, sys.argv[1:4])
    w = None
    for n in sys.argv[4:]:
        c, data, x, a = one(n, compact, clock, track)
        print(n, c, file=sys.stderr)
        for out in rows(n, data, x, a):
            if w is None:
                w = csv.DictWriter(
                    sys.stdout, fieldnames=list(out), lineterminator="\n"
                )
                w.writeheader()
            w.writerow(out)
