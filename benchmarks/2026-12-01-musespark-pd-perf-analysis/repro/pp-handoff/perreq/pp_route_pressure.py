"""Observe D pressure at decisions without looking ahead to a later gauge.

Match both D workers at the same logged route time. Restrict the second
diagnostic to new assignments. This cannot estimate latency at an unchosen
worker. Preallocation queue size includes handshakes, not just ready entries.
"""

import argparse
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

from phase_tail30 import route_index
from pp_room_phases import events
from pp_route_bracket import bounded_routes
from target_mix import extract


def prior(times, at, age):
    i = bisect_left(times, at) - 1
    return i if i >= 0 and at - times[i] <= age else None


def gauges(file):
    out = defaultdict(list)
    for line in file.read_text().splitlines():
        worker, t, r, tok, p, tr, retracted, ready = map(int, line.split())
        if min(r, p, tr, ready, retracted) < 0:
            raise ValueError("Negative request gauge")
        out[worker].append((t, r, p, tr, ready, tok))
    times = {i: [row[0] for row in rows] for i, rows in out.items()}
    if sorted(out) != [0, 1] or any(t != sorted(t) for t in times.values()):
        raise ValueError("Expected two ordered D streams")
    return out, times


def report(name, root, routes, rows, age):
    d = routes / name
    roles = route_index(d)
    src = Path("perreq", name + ".jsonl")
    turns, drops = extract(src)
    if drops:
        raise ValueError("Client errors")
    mapping = bounded_routes(src, d / "router.log", include_time=True)
    marks = events(root / (name + ".cri"))
    obs, dates = gauges(root / (name + ".qq"))
    stats = defaultdict(list)
    lo = min(t.start for t in turns.values())
    hi = max(t.end for t in turns.values())
    for t in turns.values():
        rec = mapping.get(t.start)
        if rec is None:
            continue
        room = str(rec["room"])
        offer = marks.get(room, {}).get("store_offer")
        if not offer or int(offer[2]["prompt"]) not in (
            t.prompt,
            (t.prompt - 1) // 256 * 256,
        ):
            continue
        at = rec["decision_ns"] // 1000
        wait = offer[0] - at / 1e6
        if wait < 0 or offer[0] > t.start + t.ttft:
            continue
        rank = roles[rec["decision"]]
        stats["all"].append((wait, t.ttft))
        stats["rank" + str(rank)].append((wait, t.ttft))
        stats[rec["policy"]].append((wait, t.ttft))
        ids = [prior(dates[j], at, age * 1e6) for j in (rank, 1 - rank)]
        if None in ids:
            continue
        chosen = obs[rank][ids[0]]
        other = obs[1 - rank][ids[1]]

        def ready(q):
            return q[2] > 0 and q[1] + q[3] + q[4] >= rows

        busy = ready(chosen)
        free = other[2] == 0 and other[1] + other[3] + other[4] < rows
        v = (wait, t.ttft)
        stats["seen"].append(v)
        stats["busy" if busy else "else"].append(v)
        stats[("busy_" if busy else "else_") + str(rank)].append(v)
        if busy and free:
            stats["asym"].append(v)
            stats["asym_" + rec["policy"]].append(v)
    print(
        name,
        "seconds",
        round(hi - lo, 2),
        "age",
        age,
        "visits,mean,median,sum,mean_ttft",
    )
    for k in sorted(stats):
        w, b = zip(*stats[k])
        print(
            k, len(w), *[round(x, 4) for x in [fmean(w), median(w), sum(w), fmean(b)]]
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("routes", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--age", type=float, default=1.0)
    p.add_argument("--rows", type=int, required=True)
    a = p.parse_args()
    for n in a.names:
        report(n, a.root, a.routes, a.rows, a.age)
