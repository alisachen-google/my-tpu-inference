"""Compare prefix retention on identical turns inside a shared UTC window.

Input: the two client profiles and independent D TP0 positive-hold logs.
Require an unambiguous timestamp-bracketed router assignment. If a matched
room has no positive hold record, assume zero. Check the estimate against
the run-level landing counters before interpreting it. Aggregate only.
"""

import argparse
from pathlib import Path
import json
from typing import NamedTuple

import numpy as np

from phase_tail30 import route_index
from pp_route_bracket import bounded_routes
from reload53 import collect
from target_mix import extract


class Landing(NamedTuple):
    prompt: int
    output: int
    held: int
    received: int
    p_cached: int
    p_only: int
    ttft: float


def link(t, worker, positive, page):
    if positive is None:
        held = 0
        pages = (t.prompt + page - 1) // page
    else:
        rank, stamp, held, pages = positive
        if worker != rank or not t.start // 86400 == t.end // 86400:
            raise ValueError("Decoder or UTC date disagrees")
        lo = int(t.start % 86400)
        hi = int(t.end % 86400)
        if not lo - 1 <= stamp <= hi + 1:
            raise ValueError("Out-of-window positive hold")
        if held <= 0 or held % page or not 0 <= held <= t.prompt or pages < 0:
            raise ValueError("Invalid page count")
        if not t.prompt <= held + pages * page < t.prompt + page:
            raise ValueError("Unexpected input size")
    cached = t.prompt - t.new
    if not 0 <= cached <= t.prompt:
        raise ValueError("Invalid client cache hit")
    return Landing(
        t.prompt, t.output, held, pages * page, cached, max(0, cached - held), t.ttft
    )


def data(name, events, scratch, page):
    src = Path("perreq", name + ".jsonl")
    turns, drops = extract(src)
    stats = json.loads(Path("stall", name + ".digest.json").read_text())
    if drops or stats["output_error"] or stats["good"] != len(turns):
        raise ValueError("Incomplete client results")
    dec = route_index(events / name)
    routes = bounded_routes(src, events / name / "router.log")
    holds = {}
    for i in range(len(dec)):
        role = "decode" + (str(i + 1) if i else "")
        outline, _ = collect(name, role, scratch)
        if set(outline) & holds.keys():
            raise ValueError("One room on two workers")
        holds.update({r: (i, *a) for r, a in outline.items()})
    obs = {}
    seen = set()
    for k, t in turns.items():
        e = routes.get(t.start)
        if e is None:
            continue
        room = str(e["room"])
        if room in seen:
            raise ValueError("Repeated room")
        seen.add(room)
        obs[k] = link(t, dec[e["decision"]], holds.get(room), page)
    print(
        name,
        "turns, routed, positive",
        len(turns),
        len(obs),
        sum(r.held > 0 for r in obs.values()),
    )
    return turns, obs


def compare(keys, observed, trials, seed):
    if not keys:
        raise ValueError("Empty comparison")
    ids, index = np.unique([k[0] for k in keys], return_inverse=True)
    arr = np.array([[obs[k] for k in keys] for obs in observed], dtype=float)
    sums = arr.sum(axis=1)
    rates = 100 * sums[:, 2] / sums[:, 0]
    # Preserve all turns in a resampled session together, on both arms.
    diff = arr[1] - arr[0]
    v = np.zeros((len(ids), 6))
    values = np.column_stack(
        (diff[:, 3], diff[:, 6], arr[0, :, 0], arr[0, :, 2], arr[1, :, 0], arr[1, :, 2])
    )
    np.add.at(v, index, values)
    n = np.bincount(index)
    rng = np.random.default_rng(seed)
    blocks = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=trials)
    draws = blocks @ v
    deltas = np.column_stack(
        (
            draws[:, 0] / (blocks @ n),
            draws[:, 1] / (blocks @ n),
            100 * (draws[:, 5] / draws[:, 4] - draws[:, 3] / draws[:, 2]),
        )
    )
    return dict(
        turns=len(keys),
        sessions=len(ids),
        mean=arr.mean(axis=1).round(4).tolist(),
        held_pct=rates.round(4).tolist(),
        up_same_down=[
            int((diff[:, 2] > 0).sum()),
            int((diff[:, 2] == 0).sum()),
            int((diff[:, 2] < 0).sum()),
        ],
        candidate_minus_reference_95=np.percentile(deltas, [2.5, 97.5], axis=0)
        .round(4)
        .tolist(),
    )


def report(args):
    if args.trials < 10 or args.page != 256:
        raise ValueError("Use at least ten draws and 256-token pages")
    turns, obs = zip(
        *(data(n, args.routes, args.scratch, args.page) for n in args.names),
        strict=True,
    )
    lo = max(min(t.start for t in v.values()) for v in turns)
    hi = min(max(t.end for t in v.values()) for v in turns)
    if hi <= lo:
        raise ValueError("No simultaneous measurements")
    common = sorted(set(obs[0]) & set(obs[1]))
    keys = [
        k
        for k in common
        if all(lo <= v[k].start and v[k].end <= hi and v[k].rate > 0 for v in turns)
    ]
    print("columns", *Landing._fields, "CI for receive tokens, TTFT s, D held pp")
    for label, chosen in (
        ("same turn", keys),
        ("equal input and output", [k for k in keys if obs[0][k][:2] == obs[1][k][:2]]),
    ):
        if chosen:
            print(label, json.dumps(compare(chosen, obs, args.trials, args.seed)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("routes", type=Path)
    ap.add_argument("scratch", type=Path)
    ap.add_argument("names", nargs=2)
    ap.add_argument("--page", type=int, default=256)
    ap.add_argument("--trials", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=31)
    report(ap.parse_args())
