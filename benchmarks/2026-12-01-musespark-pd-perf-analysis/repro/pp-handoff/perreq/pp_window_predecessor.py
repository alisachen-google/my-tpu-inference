"""Counterfactual pressure test for a predecessor endpoint supplied by PP.

Uses observed push geometry. Treat availability of the older page as a
hypothesis, not a measured property. Existing checkpoints go first.
"""

import argparse
from collections import Counter
import contextlib
import csv
from pathlib import Path
import sys

import storesize as s
import leaf_replay
from pp_window_geometry import actual, geometry, solve
from pp_window_replay import simulate, useful


def add(ends, mode):
    n = ends[-1]
    if n <= s.WIN or n - 1 in ends:
        return ends
    free = len(ends) > 1 and ends[-2] >= n - s.WIN
    if mode == "share" and not free:
        return ends
    if mode == "lone" and n - (ends[-2] if len(ends) > 1 else 0) <= s.STRIDE:
        return ends
    if mode == "deep" and n <= s.STRIDE:
        return ends
    if mode == "single" and len(ends) != 1:
        return ends
    if mode == "near" and not (free or len(ends) == 1):
        return ends
    return ends[:-1] + [n - 1, n]


def with_end(base, mode):
    result = []
    extra = free = 0
    for calls in base:
        out = []
        for call in calls:
            if call[0] != "push":
                out.append(call)
                continue
            key, branch, ends = call
            ends2 = add(ends, mode)
            if ends != ends2:
                extra += 1
                more = geometry(ends2)[2] - geometry(ends)[2]
                assert more in (0, 1)
                free += more == 0
            out.append((key, branch, ends2))
        result.append(out)
    return result, extra, free


def run(n, args):
    with contextlib.redirect_stdout(sys.stderr):
        r = leaf_replay.load(n)
    meta = Path("stall", n + ".collect.txt").read_text().split()
    start, end = s.sec(meta[2]), s.sec(meta[4])
    link, _ = actual(n, r)
    orig = r.calls
    for case in args.cases:
        old = [list(c) for c in orig]
        for (j, i), g in link.items():
            k, br, ends = orig[j][i]
            if geometry(ends) == g:
                continue
            v = solve(len(br), *g, ends, case)
            assert v
            old[j][i] = (k, br, v)
        r.calls = old
        u, ref = simulate(r, args.parent, 47520, 495)
        for mode in args.modes:
            r.calls, added, free = with_end(old, mode)
            v, obs = simulate(r, args.arm, 47520, 495)
            assert ref.keys() == obs.keys()
            split = {s: Counter() for s in ("all", "exact")}
            for room, z in ref.items():
                q = r.rooms.get(room)
                if not q or "admit" not in q or not start <= q["admit"][0] < end:
                    continue
                own = r.own.get(room, 0) if q["recalled"] else q["admit"][1]
                change = useful(obs[room], own, q["p"]) - useful(z, own, q["p"])
                for label in ["all", "exact"] if z[:2] == z[2:] else ["all"]:
                    c = split[label]
                    c.update(
                        total=1,
                        more=change > 0,
                        less=change < 0,
                        saved=max(0, change),
                        lost=max(0, -change),
                        net=change,
                    )
                    c["largest"] = max(change, c["largest"])
                    c["worst"] = min(change, c["worst"])
            for label, stats in split.items():
                yield dict(
                    run=n,
                    case=case,
                    mode=mode,
                    subset=label,
                    added=added,
                    free=free,
                    **stats,
                    pages=v["evicted_pages"] - u["evicted_pages"],
                    windows=v["evicted_windows"] - u["evicted_windows"],
                    released=v["superseded_windows"] - u["superseded_windows"],
                    resumed=v["resumed_at_spare"] - u["resumed_at_spare"],
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parent", type=Path)
    p.add_argument("arm", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--cases", nargs="+", default=["prior"])
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["share", "lone", "all", "single", "near", "deep"],
        default=["share", "lone", "all", "single", "near", "deep"],
    )
    args = p.parse_args()
    wr = None
    for n in args.names:
        for row in run(n, args):
            if not wr:
                wr = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                wr.writeheader()
            wr.writerow(row)
            sys.stdout.flush()
