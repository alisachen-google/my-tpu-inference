"""Split cap vacancy by outstanding client turns and confirmed route offers.

Pass an AgentX client export, a turn_eviction event directory and D row cap.
Counter windows include late network delivery. They bound apparent slack.
"""

import argparse
import collections
from pathlib import Path

from target_mix import extract
from turn_eviction import checked, events, routes


def measure(profile, folder, cap, routes_only=False, rounding=1.0):
    turns, _ = extract(profile)
    mapping = routes(profile, folder / "router.log")
    rooms, _, _ = events(folder)
    timed = []
    decisions = collections.defaultdict(list)
    events_by_time = []
    workers = set()
    for q in turns.values():
        first = q.start + q.ttft
        if routes_only:
            decision = mapping.get(q.start)
            if not decision:
                continue
            worker = decision["decision"]
            offer = admission = boot = first
        else:
            dec = checked(mapping, rooms, q, 256)
            if dec is None:
                continue
            worker, room = dec
            offer = room["store_offer"]["time"]
            if not room.get("bootstrap"):
                continue
            boot = room["bootstrap"]["time"]
            admission = room["admit"]["time"]
        policy = mapping[q.start]["policy"]
        if q.end < first - 0.001:
            continue
        first = min(q.end, first)
        # A server event timestamped in whole seconds has definitely
        # occurred by the following second. Lower fractions test sensitivity.
        # The admit event marks the first P checkpoint after scheduling.
        routed = min(first, max(q.start, offer + rounding))
        left_queue = min(first, max(routed, boot + rounding))
        ready = min(first, max(left_queue, admission + rounding))
        decisions[policy].append((q.ttft, first - routed, q.generation))
        workers.add(worker)
        timed.append(q)
        for t, k, delta in [
            (q.start, 0, 1),
            (routed, 1, 1),
            (left_queue, 4, 1),
            (first, 4, -1),
            (ready, 3, 1),
            (first, 3, -1),
            (first, 0, -1),
            (first, 1, -1),
            (first, 2, 1),
            (q.end, 2, -1),
        ]:
            events_by_time.append((t, worker, k, delta))
    if not timed:
        print("no routes")
        return
    t0 = min(q.start for q in timed)
    duration = max(q.end for q in timed) - t0
    rows = {w: [0, 0, 0, 0, 0] for w in workers}
    clock = t0
    totals = collections.Counter()
    for t, w, k, d in sorted(events_by_time):
        dt = t - clock
        clock = t
        if dt > 0:
            other = sum(v[0] for v in rows.values())
            busy = 0
            for pending, admitted, running, seen_p, booted in rows.values():
                assert pending >= admitted >= booted >= seen_p >= 0 and running >= 0
                totals["active"] += dt * running
                totals["above cap"] += dt * max(0, running - cap)
                spare = max(0, cap - running)
                totals["after bootstrap"] += dt * min(spare, booted)
                totals["after checkpoint"] += dt * min(spare, seen_p)
                busy += max(pending - spare, 0)
                upstream = max(0, spare - pending)
                totals["vacant"] += dt * spare
                totals["at least one offered"] += dt * min(spare, admitted)
                totals["other local outstanding"] += dt * (
                    min(spare, pending) - min(spare, admitted)
                )
                totals["vacant without local work"] += dt * upstream
                if other == 0:
                    totals["no pending anywhere"] += dt * spare
            totals["movable offered upper"] += dt * min(
                sum(max(cap - r - p, 0) for p, a, r, *_ in rows.values()),
                sum(max(0, a - max(cap - r, 0)) for p, a, r, *_ in rows.values()),
            )
            totals["movable any upper"] += dt * min(
                sum(max(cap - r - p, 0) for p, a, r, *_ in rows.values()), busy
            )
        rows[w][k] += d
    print(
        profile.name,
        len(timed),
        "of",
        len(turns),
        "workers",
        len(workers),
        "cap",
        cap,
        "seconds",
        round(duration, 2),
    )
    if routes_only:
        for name in [
            "after checkpoint",
            "after bootstrap",
            "at least one offered",
            "movable offered upper",
        ]:
            totals.pop(name, None)
        totals["local outstanding"] = totals.pop("other local outstanding")
    print("mean rows", {k: round(x / duration, 4) for k, x in totals.items()})
    for policy, values in sorted(decisions.items()):
        print(
            policy,
            len(values),
            "mean TTFT, post offer, active" if not routes_only else "mean TTFT, active",
            *[
                round(sum(v) / len(v), 2)
                for v in list(zip(*values))[:: 2 if routes_only else 1]
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("profile", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("cap", type=int)
    p.add_argument(
        "--routes-only",
        action="store_true",
        help="Allow an exact router join alone. No event timing is inferred.",
    )
    p.add_argument(
        "--rounding",
        type=float,
        default=1,
        help="Event timestamp position within the whole logged second. Vary between 0 and 1.",
    )
    args = p.parse_args()
    assert args.cap > 0 and 0 <= args.rounding <= 1
    measure(args.profile, args.folder, args.cap, args.routes_only, args.rounding)
