"""Partition large sticky D arrivals using observed holds and trace-block proxies.

The overlap of input and the source trace is a proxy. Replay text can change.
Require a prior completed visit to the same D with the same affinity key.
Separate the subset also seen cached on P, and retain the denominator of
large arrivals, including those with no positive D hold. Print aggregates only.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import json
import math

from kvcauses import Trace, shared
from pp_matched_landing import data
from pp_route_bracket import bounded_routes


def overlap(now, old, current, previous, page=256):
    if not now or not old or not now.get("h") or not old.get("h"):
        return None
    if min(current, previous, now["in"], old["in"], page) <= 0:
        raise ValueError("Invalid trace or prompt length")
    common = shared(now["h"], old["h"]) * 64
    scoped = min(
        current, previous, common * current // now["in"], common * previous // old["in"]
    )
    return scoped // page * page


def parts(land, guess, page=256):
    if (
        page <= 0
        or not 0 <= land.p_cached <= land.prompt
        or land.held < 0
        or land.held % page
    ):
        raise ValueError("Invalid cache boundaries")
    if (
        land.received != math.ceil(land.prompt / page) * page - land.held
        or land.received < 0
    ):
        raise ValueError("Inconsistent landing")
    if guess is None:
        return Counter(unclassified=land.received)
    if guess % page or not 0 <= guess <= land.prompt:
        raise ValueError("Invalid estimate")
    confirmed_p = land.p_cached // page * page
    top = max(guess, land.held)
    split = min(top, max(confirmed_p, land.held))
    return Counter(
        p_and_source=split - land.held,
        source_only=top - split,
        beyond_proxy=land.received + land.held - top,
    )


def rows(name, routes, scratch, trace):
    path = Path("perreq", name + ".jsonl")
    turns, landings = data(name, routes, scratch, 256)
    mapping = bounded_routes(path, routes / name / "router.log", include_time=True)
    sessions = defaultdict(list)
    files = {}
    with path.open() as f:
        for line in f:
            d = json.loads(line)["metadata"]
            if d["benchmark_phase"] != "profiling" or d.get("was_cancelled"):
                continue
            key = tuple(
                d[k]
                for k in (
                    "conversation_id",
                    "turn_index",
                    "source_trace_id",
                    "source_outer_idx",
                    "agent_depth",
                )
            )
            if key in landings:
                files[key] = trace.entry(d)
    for k in sorted(landings, key=lambda k: turns[k].start):
        t = turns[k]
        v = landings[k]
        d = mapping[t.start]
        worker = d["decision"]
        key = d["key"]
        if not key:
            raise ValueError("Missing session key")
        candidates = []
        count = 0
        for old in sessions[key, worker]:
            q = turns[old]
            if q.end > t.start or old[2] != k[2]:
                continue
            count += 1
            length = overlap(files[k], files[old], v.prompt, landings[old].prompt)
            if length is not None:
                candidates.append((length, q.end))
        sessions[key, worker].append(k)
        if d["policy"] != "sticky":
            continue
        guess, stop = max(candidates, default=(None, None))
        yield (
            v,
            parts(v, guess),
            guess,
            (t.start - stop if stop is not None else None),
            count,
        )


def summary(items, threshold=65536):
    total = defaultdict(Counter)
    for v, parts_, guess, age, count in items:
        groups = ["sticky"]
        if v.received >= threshold:
            groups += ["large", "positive" if v.held else "missing_hold"]
            if guess is None:
                groups += ["no_trace" if count else "no_prior"]
            else:
                groups += [
                    "both_large"
                    if parts_["p_and_source"] >= threshold
                    else "source_large"
                    if parts_["p_and_source"] + parts_["source_only"] >= threshold
                    else "other_large"
                ]
                groups += [
                    "age_lt30"
                    if age < 30
                    else "age_30_120"
                    if age < 120
                    else "age_ge120"
                ]
        else:
            groups += ["small"]
        if sum(parts_.values()) != v.received:
            raise ValueError("Conservation")
        for label in groups:
            total[label].update(
                n=1,
                prompt=v.prompt,
                held=v.held,
                received=v.received,
                ttft=v.ttft,
                p_only=max(0, v.p_cached - v.held),
                positive=int(v.held > 0),
                **parts_,
            )
    return total


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("routes", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--limit", type=int, default=65536)
    args = parser.parse_args()
    if len(args.names) != len(set(args.names)) or args.limit <= 0:
        raise ValueError("Invalid arguments")
    trace = Trace()
    totals = defaultdict(Counter)
    for n in args.names:
        stats = summary(rows(n, args.routes, args.scratch, trace), args.limit)
        for key, val in stats.items():
            totals[key].update(val)
        print(n, json.dumps(stats, sort_keys=True))
    print("combined", json.dumps(totals, sort_keys=True))


if __name__ == "__main__":
    main()
