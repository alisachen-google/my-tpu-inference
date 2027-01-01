"""Measure the committed, unoffered D-store FULL suffix still missing at P admission."""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from pp_ratio_budget import seconds
from pp_store_gap import events


def groups(n):
    left, right = map(
        seconds, Path("stall", n + ".collect.txt").read_text().split()[2:5:2]
    )
    q = {}
    out = defaultdict(Counter)
    for s in ("d", "d2"):
        for t, k, f in events(Path("stall", n + "." + s + ".live.txt"), "TP0"):
            if k != "store_offer" or f["room"] == "0":
                continue
            if f["room"] in q:
                raise ValueError("Repeated offer")
            q[f["room"]] = (t, s, f)
    visited = set()
    for t, k, a in events(Path("stall", n + ".p.live.txt"), "PP0"):
        if k != "admit" or a["room"] == "0" or not left <= t % 86400 < right:
            continue
        room = a["room"]
        assert room not in visited
        visited.add(room)
        if room not in q:
            continue
        ts, s, f = q[room]
        p = int(a["prompt"])
        hit = int(a["device"]) + int(a["host"])
        offer = int(f.get("offered_pages", 0)) * 256
        held = int(f.get("stored_pages", 0)) * 256
        flying = int(f.get("landing_pages", 0)) * 256
        assert (
            0 <= offer <= held <= p
            and offer == int(f.get("resumable_pages", 0)) * 256
            and ts <= t + 1
        )
        if p >= 1280:
            assert a["sid"] == f["sid"]
        window = max(0, held - max(hit, offer))
        tail = held - offer
        parts = ["all", "zero" if not offer else "short"]
        if window:
            parts += ["miss"]
            if window >= 16384:
                parts += ["long"]
            if window >= 65536:
                parts += ["large"]
            if offer == 0:
                assert f["reason"] == "window_missing"
                parts += ["no_swa"]
            if p - held <= 4096:
                parts += ["near"]
        if tail:
            parts += ["partial"]
        for g in parts:
            out[g].update(
                n=1,
                p=p,
                new=p - hit,
                committed=held,
                offered=offer,
                raw=tail,
                gap=window,
                landing=max(0, held + flying - max(hit, held)),
                late=max(0, offer - hit),
                taken=window > 0,
            )
    print(n, len(visited), len(visited) - out["all"]["n"], file=sys.stderr)
    for g, v in sorted(out.items()):
        yield dict(run=n, group=g, **v)


if __name__ == "__main__":
    writer = None
    for n in sys.argv[1:]:
        for v in groups(n):
            if not writer:
                writer = csv.DictWriter(
                    sys.stdout, fieldnames=list(v), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(v)
