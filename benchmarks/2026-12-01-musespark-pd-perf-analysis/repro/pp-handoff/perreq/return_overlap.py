"""Test whether PP0 started the ninth forward before PP7 finished the first.

Usage: python3 perreq/return_overlap.py stall/NAME.prefill.gz HH:MM:SS HH:MM:SS
Uses the PJRT intervals aligned by stagewait.py. Report overlap with F0's
execution after its previous forward finished, excluding any earlier queueing.
Overlap is a mechanism check, not time saved. Only consecutive ordinals are
usable. >9 in flight is inconsistent with PP8 at async depth one.
"""

import collections
import contextlib
import io
import runpy
from pathlib import Path


def summarize(g):
    first, *_, last = g["ORDER"]
    al, idx, prev = g["al"], g["idx"], g["prev"]
    counts = collections.Counter()
    wall = collections.Counter()
    for k in g["R"]:
        if any(
            any(k - i not in idx[d] for i in range(11))
            or idx[d][k] - idx[d][k - 10] != 10
            for d in g["ORDER"]
        ):
            counts["broken"] += 1
            continue
        ready = prev[first][k]
        if ready < g["A"] or al[last][k - 10][1] > ready:
            counts["edge"] += 1
            continue
        launch, end, _ = al[first][k]
        oldest = al[last][k - 8][1]
        start = max(ready, launch)
        if al[last][k - 9][1] > start + 0.0001:
            counts["over_depth"] += 1
            continue
        counts["eligible"] += 1
        if launch + 0.0001 < oldest:
            counts["issued_early"] += 1
        if oldest <= ready:
            continue
        counts["tail_pending"] += 1
        wall["pending"] += oldest - ready
        wall["idle"] += min(start, oldest) - ready
        concurrent = min(end, oldest) - start
        if concurrent > 0.0001:
            counts["overlapped"] += 1
            wall["overlapped"] += concurrent
            if concurrent > 0.010:
                counts["over_10ms"] += 1
    return counts, wall


if __name__ == "__main__":
    with contextlib.redirect_stdout(io.StringIO()):
        stage = runpy.run_path(str(Path(__file__).with_name("stagewait.py")))
    counts, wall = summarize(stage)
    print("matched", len(stage["R"]), dict(counts))
    print("seconds", {k: round(v, 4) for k, v in wall.items()})
