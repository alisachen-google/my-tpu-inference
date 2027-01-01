"""Measure single-decision sensitivity of 1P2D decode affinity on observed samples.

Keep the real session history and both scores fixed at each decision, including
cooldown timestamps. This is a screen for a live experiment. A changed routing
outcome can change every later score, queue and cache. Report observed transfers
on the real path only. No request data are printed.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from pp_matched_landing import data
from pp_route_bracket import bounded_routes


def spill(load, other, age, delta=500_000, cooldown=60, ratio=1.25):
    if (
        ratio < 1
        or min(load, other, age, delta, cooldown) < 0
        or not all(math.isfinite(x) for x in [load, other, delta, cooldown, ratio])
        or math.isnan(age)
    ):
        raise ValueError("Invalid decode score or prior move time")
    return (
        age >= cooldown
        and load >= 1_000_000
        and load > ratio * other
        and load - other >= delta
    )


def decision(record, previous):
    """Return the observed soft gate's inputs. Require a verified old pin."""
    policy = record["policy"]
    dst = record["decision"]
    if record["load_name"] != "decode_resident_kv":
        raise ValueError("Unexpected decode metric")
    samples = record["sampled_references"]
    scores = dict(samples)
    if len(samples) != 2 or len(scores) != 2 or dst not in scores:
        raise ValueError("Expected two distinct workers")
    if policy == "fallback_no_affinity":
        return None
    if previous is None or previous not in scores:
        raise ValueError("Missing pinned worker")
    moved = policy == "fallback_overloaded" and record["rejection"] == "primary:load"
    if not moved and (policy != "sticky" or record["rejection"] is not None):
        raise ValueError("Unexpected gate or policy")
    if (previous != dst) != moved:
        raise ValueError("Pin transition disagrees with log")
    (peer,) = scores.keys() - {previous}
    return scores[previous], scores[peer], moved


def logged(log):
    states, moves, result = {}, {}, {}
    clock = 0.0
    with log.open(errors="replace") as lines:
        for line in lines:
            if '"pool":"decode"' not in line or '{"room"' not in line:
                continue
            record = json.JSONDecoder().raw_decode(line[line.index('{"room"') :])[0]
            t = datetime.strptime(line[1:24], "%Y-%m-%d %H:%M:%S,%f")
            now = t.replace(tzinfo=timezone.utc).timestamp()
            session = record["key"]
            room = str(record["room"])
            if room in result or not session or now < clock:
                raise ValueError("Duplicate room, empty key or decreasing time")
            clock = now
            pair = decision(record, states.get(session))
            states[session] = record["decision"]
            age = now - moves.get(session, -math.inf)
            result[room] = None if pair is None else (*pair, age)
            if pair is not None and pair[-1]:
                moves[session] = now
    return result


def analyze(name, routes, scratch):
    path = routes / name / "router.log"
    history = logged(path)
    turns, actual = data(name, routes, scratch, 256)
    mapping = bounded_routes(Path("perreq", name + ".jsonl"), path)
    totals = defaultdict(Counter)
    for k, landing in actual.items():
        room = str(mapping[turns[k].start]["room"])
        sample = history[room]
        labels = ["all"]
        if sample is None:
            labels += ["new"]
        else:
            load, peer, moved, age = sample
            labels += ["spill" if moved else "sticky"]
            if spill(load, peer, age) != moved:
                labels += ["disagree"]
            elif moved:
                for t in (1.30, 1.35, 1.40, 1.5, 1.75, 2.0):
                    if not spill(load, peer, age, ratio=t):
                        labels += [f"retain_x{t}"]
                if not spill(load, peer, age, delta=1_000_000):
                    labels += ["retain_1m"]
                if not spill(load, peer, age, delta=750_000):
                    labels += ["retain_750k"]
                if not spill(load, peer, age, cooldown=120):
                    labels += ["retain_120s"]
            else:
                if spill(load, peer, age, ratio=1.15):
                    labels += ["add_x1.15"]
                if spill(load, peer, age, delta=250_000):
                    labels += ["add_250k"]
                if spill(load, peer, age, cooldown=15):
                    labels += ["add_15s"]
        for label in labels:
            totals[label].update(
                n=1,
                prompt=landing.prompt,
                held=landing.held,
                received=landing.received,
                ttft=landing.ttft,
                large=int(landing.received >= 65536),
            )
    if totals["all"]["n"] == 0:
        raise ValueError("Missing matched routes")
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("routes", type=Path)
    p.add_argument("scratch", type=Path)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    pooled = defaultdict(Counter)
    if len(args.names) != len(set(args.names)):
        raise ValueError("Repeated job")
    for n in args.names:
        rows = analyze(n, args.routes, args.scratch)
        print(n, json.dumps(rows, sort_keys=True))
        for key, row in rows.items():
            pooled[key].update(row)
    print("combined", json.dumps(pooled, sort_keys=True))


if __name__ == "__main__":
    main()
