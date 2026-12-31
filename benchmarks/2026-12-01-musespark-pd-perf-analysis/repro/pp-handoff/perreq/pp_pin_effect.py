"""Audit first placements against the router's ordered resident-KV sample.

A different destination is a pin change relative to least-resident only if
the sample is complete and neither worker could have hit the hard guardrail.
Do not infer a second path's completion time or if either queue was empty.
"""

from collections import Counter
from pathlib import Path
import argparse
from statistics import median
import math
import json

from pp_route_bracket import bounded_routes
from pp_room_phases import build, compare


def choice(d):
    samples = d["sampled_references"]
    if d.get("pool") != "decode" or d["load_name"] != "decode_resident_kv":
        raise ValueError("Expected resident decode score")
    refs = dict(samples)
    dst = d["decision"]
    if (
        len(refs) != 2
        or len(samples) != 2
        or dst not in refs
        or any(not math.isfinite(x) or x < 0 for x in refs.values())
    ):
        raise ValueError("Expected two distinct valid decode scores")
    first, score = min(samples, key=lambda it: it[1])
    return first != dst, refs[dst] - score


def group(items):
    # A sticky turn descends from a changed pin only until the next spill.
    # Require unambiguous decisions in the measured window.
    state = {}
    out = {}
    for key, d in items:
        tok = d["key"]
        flag = d["policy"]
        if not tok or key in out:
            raise ValueError("Missing session or repeated turn")
        if flag == "fallback_no_affinity":
            alt, penalty = choice(d)
            label = "moved" if alt else "ordinary"
            state[tok] = (d["decision"], label)
        elif flag == "sticky":
            old, cause = state.get(tok, (None, None))
            if old is not None and old != d["decision"]:
                raise ValueError("Sticky destination disagrees with prior decision")
            label = "next_" + cause if cause else "untracked"
            penalty = None
        else:
            state.pop(tok, None)
            label = "spill"
            penalty = None
        out[key] = label, penalty
    return out


def collect(name, root, gates, scratch):
    p = Path("perreq", name + ".jsonl")
    turns, values = build(name, (gates, root, scratch), 0)
    matches = bounded_routes(p, root / name / "router.log", include_time=True)
    if any(t.start not in matches for t in turns.values()):
        raise ValueError("Ambiguous profiling join")
    decisions = {key: matches[row.start] for key, row in turns.items()}
    order = sorted(decisions.items(), key=lambda item: item[1]["decision_ns"])
    keys = [(d["key"], d["decision_ns"]) for key, d in order]
    if len(set(keys)) != len(keys):
        raise ValueError("Unordered session events")
    tags = group(order)
    gaps = [p for label, p in tags.values() if label == "moved"]
    print(
        name,
        len(turns),
        dict(Counter(lab for lab, _ in tags.values())),
        "extra score min/median/max",
        [round(x, 1) for x in (min(gaps), median(gaps), max(gaps))] if gaps else [],
    )
    return turns, values, tags


def diagnostics(basic, trial):
    x, a, u = basic
    y, b, v = trial
    lo = max(min(t.start for t in r.values()) for r in [x, y])
    hi = min(max(t.end for t in r.values()) for r in [x, y])
    if not lo < hi:
        raise ValueError("No overlap")
    keys = sorted(
        k
        for k in a.keys() & b.keys()
        if all(lo <= r[k].start and r[k].end <= hi and r[k].rate > 0 for r in [x, y])
    )
    print(
        "client→route, route→offer, offer→bootstrap, bootstrap→checkpoint, checkpoint→first, TTFT, received, device, host, recalled"
    )
    for label in [
        "all",
        "moved",
        "ordinary",
        "next_moved",
        "next_ordinary",
        "spill",
        "untracked",
    ]:
        both = [k for k in keys if label == "all" or v[k][0] == label]
        if not both:
            continue
        stats = compare(both, a, b)
        stats["ref_tags"] = dict(Counter(u[k][0] for k in both))
        print(label, json.dumps(stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("routes", type=Path)
    p.add_argument("signals", type=Path)
    p.add_argument("scratch", type=Path)
    p.add_argument("pair", nargs=2)
    args = p.parse_args()
    diagnostics(
        *(collect(n, args.routes, args.signals, args.scratch) for n in args.pair)
    )
