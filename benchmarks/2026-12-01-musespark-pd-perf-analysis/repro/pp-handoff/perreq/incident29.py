"""Attribute PP0 steps to the four excess admissions of the warmup burst.

Run after turn_eviction.py against the two original clients. Only show
aggregate timings and the fresh-count gap, never client identifiers.
"""

import argparse
from pathlib import Path

from admit_wait29 import join_diagnostics
from continuations29 import map_diag, necessary, report
from paired_recency import history
from target_mix import p90


def main(name, ref, width):
    turns, _, join, degrees = join_diagnostics(name, Path.cwd())
    x, records = map_diag(str(Path("ewave29") / name))
    n = {pos: ids for pos, ids, _, _ in necessary(x, records)}
    other, prev = history(Path(ref + ".r28"))
    _, old = history(Path(name + ".r28"))
    t0 = min(v.start for v in turns.values())
    t1 = min(v.start for v in other.values())
    rated = {
        k
        for k, v in turns.items()
        if v.start < t0 + width
        and k in other
        and other[k].start < t1 + width
        and v.output == other[k].output
        and min(v.rate, other[k].rate) > 0
    }
    large = {k for k in rated if turns[k].new - other[k].new >= 65536}
    assert len(large) == 4
    print(
        "total, rated, four, extra",
        len(turns),
        len(rated),
        len(large),
        sum(turns[k].new - other[k].new for k in large),
    )
    print(
        "PP p90 with and without",
        p90([turns[k] for k in rated]),
        p90([turns[k] for k in rated - large]),
    )
    used = set()
    for k in sorted(large, key=lambda k: -turns[k].new):
        assert prev[k][0] == old[k][0]
        assert len(join[k]) == 1
        pos, _, wait, _ = join[k][0]
        assert degrees[pos] == 1 and records[pos][2] == turns[k].new
        ix = n[pos]
        assert not used.intersection(ix)
        assert x[ix[-1], 0] < t0 % 86400 + width
        used.update(ix)
        print(
            "turn, extra, AGG and PP TTFT, PP queue, steps (exclusive / all) and PP0 seconds",
            turns[k].prompt,
            turns[k].new - other[k].new,
            round(other[k].ttft, 4),
            round(turns[k].ttft, 4),
            wait,
            len(ix[x[ix, 1] == 1]),
            len(ix),
            round(x[ix[x[ix, 1] == 1], 10].sum() / 1000, 4),
            round(x[ix, 10].sum() / 1000, 4),
        )
    report("all four", x, sorted(used))
    report(f"time before {width}s", x, (x[:, 0] < t0 % 86400 + width))
    report("whole run", x, x[:, 0] > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("reference")
    parser.add_argument("--width", type=int, default=180)
    args = parser.parse_args()
    main(args.run, args.reference, args.width)
