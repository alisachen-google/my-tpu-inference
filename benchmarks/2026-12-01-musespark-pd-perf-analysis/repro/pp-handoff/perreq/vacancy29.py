"""Bound instantaneous row redistribution and local work on a pipeline replay.

Input is a profiling client export and an event directory as in turn_eviction.
The client window is independent of the device. A turn remains outstanding
from request start through the first observed token. It then occupies one
client-visible stream until the last response. Stage markers are whole-second
log events, so both edges of the logged second are evaluated.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import fmean

from target_mix import extract
from turn_eviction import checked, events, routes


def client_keys(profile, *, exclude_collisions=False):
    """Reject ambiguous float times, or exclude their entire sessions.

    The room matcher uses epoch seconds as float64. Different raw nanoseconds
    can round to the same key, even when raw starts are unique. Drop whole
    sessions to prevent rematching a collided room to a later request.
    """
    keys = {}
    blocked = set()
    with profile.open() as lines:
        for line in lines:
            d = json.loads(line)["metadata"]
            start = d["request_start_ns"] / 1e9
            key = d["x_correlation_id"]
            if start in keys:
                if not exclude_collisions:
                    raise ValueError("Rounded start collision in client profile")
                blocked.update((keys[start], key))
            keys[start] = key
    return keys, {start for start, key in keys.items() if key in blocked}


def recover(profile, folder, turns, mapping, rooms, *, excluded=None):
    """Recover sessions with extra room records from a strict unique match."""
    keys, blocked = client_keys(profile, exclude_collisions=excluded is not None)
    if excluded is not None and blocked != excluded:
        raise ValueError("Client profile exclusions changed during matching")
    candidates = defaultdict(list)
    with (folder / "router.log").open(errors="replace") as lines:
        for line in lines:
            if '"pool":"decode"' in line and '{"room"' in line:
                rec = json.JSONDecoder().raw_decode(line[line.index('{"room"') :])[0]
                candidates[rec["key"]].append(rec)
    used = {str(d["room"]) for d in mapping.values() if d}
    edges = defaultdict(list)
    degrees = Counter()
    for q in turns.values():
        if q.start in blocked or mapping.get(q.start):
            continue
        for d in candidates[keys[q.start]]:
            room = str(d["room"])
            if room in used:
                continue
            match = checked({q.start: d}, rooms, q, 256)
            if not match or not match[1].get("bootstrap"):
                continue
            o, b, a = [match[1][k] for k in ("store_offer", "bootstrap", "admit")]
            if int(b["prompt"]) != q.prompt:
                continue
            if (
                not q.start - 1
                <= o["time"]
                <= b["time"]
                <= a["time"]
                <= q.start + q.ttft + 0.001
            ):
                continue
            edges[q.start].append(d)
            degrees[room] += 1
    return {
        t: dd[0]
        for t, dd in edges.items()
        if len(dd) == 1 and degrees[str(dd[0]["room"])] == 1
    }


def ledger(turns, mapping, rooms):
    table = {}
    used = set()
    for q in turns.values():
        route = mapping.get(q.start)
        if not route:
            table[q.start] = (None, None)
            continue
        key = str(route["room"])
        assert key not in used
        used.add(key)
        room = None
        match = checked(mapping, rooms, q, 256)
        if match and match[1].get("bootstrap"):
            o, b, a = [match[1][k] for k in ("store_offer", "bootstrap", "admit")]
            if o["time"] <= b["time"] <= a["time"] <= q.start + q.ttft + 0.001:
                room = match[1]
        table[q.start] = (route["decision"], room)
    return table


def integrate(turns, table, cap, duration):
    workers = {w for w, _ in table.values() if w is not None}
    assert len(workers) >= 2
    changes = []

    def interval(w, key, t0, t1):
        if t1 <= t0:
            return
        changes.append((t0, w, key, 1))
        changes.append((t1, w, key, -1))

    for q in turns.values():
        worker, room = table[q.start]
        assert q.start + q.ttft <= q.end + 0.001
        first = min(q.start + q.ttft, q.end)
        interval(worker, "active", first, q.end)
        interval(worker, "pending", q.start, first)
        if not room:
            interval(worker, "unknown", q.start, first)
            continue
        for ev in ("store_offer", "bootstrap", "admit"):
            for side in (0, 1):
                t = max(q.start, room[ev]["time"] + side)
                interval(worker, ev + str(side), t, first)
        # Lower bounds for a turn lying strictly in the bootstrap-to-checkpoint
        # interval, disjoint by host use at the checkpoint.
        t0 = max(q.start, room["bootstrap"]["time"] + 1)
        t1 = min(first, room["admit"]["time"])
        a = room["admit"]
        group = (
            "host"
            if int(a["host"]) > 0
            else "device"
            if int(a["device"]) > 0
            else "cold"
        )
        interval(worker, group, t0, t1)
        if q.new >= 65536:
            interval(worker, "large", t0, t1)
        if (
            room.get("recall_decision", {})
            and room["recall_decision"]["decision"] == "pull"
        ):
            interval(worker, "pull", t0, t1)

    states = {w: Counter() for w in workers | {None}}
    totals = Counter()
    last = min(q.start for q in turns.values())
    for t, w, k, d in sorted(changes, key=lambda x: x[0]):
        dt = t - last
        if dt > 0:
            unknown = states[None]
            spill = idle = 0
            for worker in workers:
                s = states[worker]
                free = max(0, cap - s["active"])
                spare = max(0, free - s["pending"])
                spill += max(0, s["pending"] - free)
                idle += spare
                totals["active"] += dt * s["active"]
                totals["above_cap"] += dt * max(0, s["active"] - cap)
                totals["vacant"] += dt * free
                totals["local"] += dt * min(free, s["pending"])
                totals["unused_after_local"] += dt * spare
                for key in ("store_offer", "bootstrap", "admit"):
                    totals[key + "_lo"] += dt * min(free, s[key + "1"])
                    totals[key + "_hi"] += dt * min(free, s[key + "0"] + s["unknown"])
                # Allocate vacant rows to later phases first, with the
                # least favorable edge of each logged second for each bound.
                totals["in_p_lo"] += dt * max(
                    0,
                    min(free, s["bootstrap1"]) - min(free, s["admit0"] + s["unknown"]),
                )
                totals["in_p_hi"] += dt * (
                    min(free, s["bootstrap0"] + s["unknown"]) - min(free, s["admit1"])
                )
                for key in ("host", "device", "cold", "large", "pull"):
                    totals[key + "_outstanding"] += dt * s[key]
                    totals[key + "_with_space"] += dt * min(free, s[key])
            # An unknown active stream can take one more local slot, displacing
            # at most one local waiter. Unknown waiting work adds at most one
            # more overflow per request. Neither increases available space.
            totals["movable_known"] += dt * min(idle, spill)
            totals["movable_upper"] += dt * min(
                idle, spill + unknown["pending"] + unknown["active"]
            )
            totals["unknown_active"] += dt * unknown["active"]
            totals["unknown_pending"] += dt * unknown["pending"]
        last = t
        states[w][k] += d
        assert states[w][k] >= 0
    assert all(not +s for s in states.values())
    assert (
        abs(
            totals["active"]
            + totals["unknown_active"]
            - sum(max(0, q.generation) for q in turns.values())
        )
        < 0.01
    )
    return {k: round(v / duration, 5) for k, v in totals.items()}


def summarize(profile, folder, cap, duration=None):
    turns, _ = extract(profile)
    rooms, _, _ = events(folder)
    mapping = routes(profile, folder / "router.log")
    window = max(q.end for q in turns.values()) - min(q.start for q in turns.values())
    duration = duration or window
    print(profile.name, len(turns), cap, round(window, 3), duration)
    for restored in (False, True):
        if restored:
            mapping.update(recover(profile, folder, turns, mapping, rooms))
        table = ledger(turns, mapping, rooms)
        print(
            "restored",
            restored,
            "mapped",
            sum(w is not None for w, _ in table.values()),
            "complete",
            sum(bool(room) for _, room in table.values()),
        )
        print(json.dumps(integrate(turns, table, cap, duration), sort_keys=True))
    if not all(w is not None for w, _ in table.values()):
        return
    bins = defaultdict(list)
    for q in turns.values():
        _, room = table[q.start]
        if not room:
            continue
        o, b, a = [room[k]["time"] for k in ("store_offer", "bootstrap", "admit")]
        f = min(q.end, q.start + q.ttft)
        o = max(q.start, min(o + 0.5, f))
        b = max(o, min(b + 0.5, f))
        a = max(b, min(a + 0.5, f))
        g = (
            "host"
            if int(room["admit"]["host"]) > 0
            else "device"
            if int(room["admit"]["device"]) > 0
            else "cold"
        )
        sample = (q.prompt, q.new, q.ttft, o - q.start, b - o, a - b, f - a)
        for group in ["all", g, "large" if q.new >= 65536 else "small"]:
            bins[group].append(sample)
        if (
            room.get("recall_decision")
            and room["recall_decision"]["decision"] == "pull"
        ):
            bins["pull"].append(sample)
    print(
        "class, count, mean prompt, fresh, TTFT, preoffer, offer-boot, boot-checkpoint, post"
    )
    for group, rows in sorted(bins.items()):
        print(group, len(rows), *[round(fmean(x), 4) for x in zip(*rows)])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("profile", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("cap", type=int)
    p.add_argument("--duration", type=float)
    summarize(**vars(p.parse_args()))
