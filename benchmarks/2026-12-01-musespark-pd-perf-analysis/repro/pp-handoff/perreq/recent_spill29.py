"""Use recorded loads and adjacent prompt sizes to replay a soft migration.

Run once per router revision with its Python bindings on PYTHONPATH. Supply
the same archive layout as spill_replay29.py. No downstream load changes
are simulated. The request start approximates the time of the LB decision.
"""

from collections import defaultdict
from pathlib import Path
from statistics import mean, median
import sys

from paired_recency import history
from spill_replay29 import recheck
from turn_eviction import prior_rows, routes


def compare(base, names):
    samples = defaultdict(list)
    for n in names:
        profile = base / (n + ".r28")
        observed = routes(profile, base / "ex29-final-events" / n / "router.log")
        turns, priors = history(profile)
        previous = prior_rows(profile)
        for k, (old_key, return_gap) in priors.items():
            if old_key not in previous:
                continue
            old, cur = previous[old_key], turns[k]
            elapsed = cur.start - old.start
            if not 0 <= elapsed < 180:
                continue
            before, after = observed.get(old.start), observed.get(cur.start)
            if not before or not after:
                continue
            loads = dict(after["sampled_references"])
            pin = before["decision"]
            moved = pin != after["decision"]
            if len(loads) != 2 or pin not in loads:
                continue
            if moved and after.get("rejection") != "primary:load":
                continue
            home, peer = loads[pin], next(x for name, x in loads.items() if name != pin)
            if moved and not (
                home >= 1e6 and home > 1.25 * peer and home - peer >= 500000
            ):
                continue
            samples[k, old_key, cur.output].append(
                (moved, n, return_gap, old, cur, home, peer)
            )
    moves = 0
    matched = []
    for entries in samples.values():
        for moved, n, gap, old, cur, home, peer in entries:
            if not moved:
                continue
            moves += 1
            alternatives = [
                (abs(age - gap), ref)
                for changed, arm, age, prev, ref, *_ in entries
                if not changed
                and arm != n
                and abs(age - gap) <= 30
                and abs(prev.prompt - old.prompt) <= 256
                and abs(ref.prompt - cur.prompt) <= 256
            ]
            if not alternatives:
                continue
            stay = min(alternatives, key=lambda p: p[0])[1]
            matched.append((cur, old, home, peer, stay))
    print("soft moves with known loads, matched", moves, len(matched))
    for scale in [1.0, 0.5]:
        held = [
            (min(old.prompt, cur.prompt), cur.new - stay.new, cur.ttft - stay.ttft)
            for cur, old, home, peer, stay in matched
            if recheck(
                cur.prompt * scale,
                old.prompt * scale,
                cur.start - old.start,
                home,
                peer,
            )
        ]
        print("estimate scale, retained moves", scale, len(held))
        if held:
            size, new, wait = zip(*held)
            print(
                "sum bounded prompt, excess fresh, mean and median extra TTFT",
                sum(size),
                sum(new),
                round(mean(wait), 4),
                round(median(wait), 4),
            )


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit("usage: recent_spill29.py DATA_DIR RUN_A RUN_B ...")
    compare(Path(sys.argv[1]), sys.argv[2:])
