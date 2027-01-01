"""Inspect candidate history only. A leading-token tag does not prove a full match."""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from pp_ratio_budget import seconds
from pp_store_gap import events


def report(n):
    left, right = map(
        seconds, Path("stall", n + ".collect.txt").read_text().split()[2:5:2]
    )
    pushes = {}
    offers = {}
    ad = []
    for t, k, f in events(Path("stall", n + ".p.live.txt"), "PP0"):
        if k == "push_begun":
            j = f["seq"]
            assert j not in pushes
            pushes[j] = (t, f)
        if k == "admit" and f["room"] != "0" and left <= t % 86400 < right:
            ad.append(f)
    count = Counter(f["sid"] for f in ad)
    for d in ("d", "d2"):
        local = defaultdict(list)
        drops = defaultdict(list)
        for t, k, f in events(Path("stall", n + "." + d + ".live.txt"), "TP0"):
            if k == "store_offer" and f["room"] != "0":
                assert f["room"] not in offers
                offers[f["room"]] = (t, f, list(local[f["sid"]]), list(drops[f["sid"]]))
            if k != "store_push":
                continue
            for item in f.get("evicted", "").split(","):
                if ":" in item:
                    sid, pages = item.split(":")
                    drops[sid].append((t, int(pages)))
            if f["result"] != "stored":
                continue
            p0 = pushes.get(f["seq"])
            if p0:
                assert all(p0[1][key] == f[key] for key in ("sid", "len"))
            local[f["sid"]].append((t, f, p0[1] if p0 else {}))
    for a in ad:
        if a["room"] not in offers:
            continue
        t, f, old, drops = offers[a["room"]]
        held = 256 * int(f.get("stored_pages", 0))
        offer = 256 * int(f.get("offered_pages", 0))
        hit = int(a["device"]) + int(a["host"])
        miss = held - max(offer, hit)
        if miss <= 0:
            continue
        poss = [(ts, v, w) for ts, v, w in old if int(v["len"]) >= held]
        ts, v, w = poss[-1] if poss else (-1, {}, {})
        first = poss[0] if poss else (-1, {}, {})

        def val(obj, k):
            return int(obj.get(k, -1))

        yield dict(
            run=n,
            gap=miss,
            stored=held,
            offered=offer,
            hit=hit,
            tail=int(a["prompt"]) - held,
            uses=count[a["sid"]],
            prior=len(old),
            possible=len(poss),
            latest_age=t - ts if poss else -1,
            removed=sum(k * 256 for tt, k in drops if tt >= ts),
            end=val(v, "len"),
            reused=val(v, "reused_pages") * 256,
            ask=val(w, "windows"),
            end_near=val(w, "in_last_window"),
            got=val(v, "windows"),
            swa=val(w, "swa_pages"),
            first_end=val(first[1], "len"),
            first_ask=val(first[2], "windows"),
            first_got=val(first[1], "windows"),
        )


if __name__ == "__main__":
    wr = None
    for n in sys.argv[1:]:
        for v in report(n):
            if wr is None:
                wr = csv.DictWriter(sys.stdout, fieldnames=list(v), lineterminator="\n")
                wr.writeheader()
            wr.writerow(v)
