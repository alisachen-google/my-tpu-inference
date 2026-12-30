"""Break down P0 dispatch gaps, cross-check D vacancies and compare PP stage service.

Use stagewait.py's PP8 PJRT alignment and feed30.py's UTC arrays. Set the number
of PP stages plus async depth minus one as the active limit when the host must
collect the next slot before dispatching this one. Gaps are conservative bounds
on concurrent device work. They do not identify the host's actual wait reason.
"""
import argparse
import contextlib
import csv
import io
import runpy
import sys
from pathlib import Path

import numpy as np


def stages(name):
    cfg = Path("stall", name + ".collect.txt").read_text().split()
    saved = sys.argv
    try:
        sys.argv = ["stagewait", "stall/" + name + ".prefill.gz", cfg[2], cfg[4]]
        with contextlib.redirect_stdout(io.StringIO()):
            return runpy.run_path(str(Path(__file__).with_name("stagewait.py")))
    finally:
        sys.argv = saved


def divide(free, submit, oldest, last):
    """Partition nonnegative gaps by the oldest and most recent PP completions."""
    if last < oldest:
        raise ValueError("non-monotone PP completions")
    issued = max(free, submit)
    full_until = min(issued, max(free, oldest))
    partial_until = min(issued, max(full_until, last))
    return full_until - free, partial_until - full_until, issued - partial_until


def fractions(clock, start, stop, segment, column):
    a, b = max(start, clock), min(stop, clock + len(segment))
    while a < b:
        k = int(a - clock)
        t = min(b, clock + k + 1)
        segment[k, column] += t - a
        a = t


def trace(g, limit):
    order, idx, al = g["ORDER"], g["idx"], g["al"]
    first, last = order[0], order[-1]
    start, stop = g["A"], g["B"]
    if start >= stop or limit < 1 or int(start) != start:
        raise ValueError("expected a same-day profile with an integer start second")
    segment = np.zeros((int(stop - start), 4))
    stages = []
    for k in g["R"]:
        # No dropped or reordered forward on any stage over the previous span.
        left = k - limit - 1
        if any(k not in idx[d] or left not in idx[d] or idx[d][k] - idx[d][left] != k - left
               or any(i not in idx[d] for i in range(left + 1, k)) for d in order):
            continue
        free = g["prev"][first][k]
        submit, done, prog = al[first][k]
        issued = max(free, submit)
        oldest = al[last][k - limit][1]
        if (free < start or done > stop or issued > done or
                al[last][left][1] > free + 1e-4 or oldest > issued + 1e-4):
            continue
        split = divide(free, issued, oldest, al[last][k - 1][1])
        p = free
        for i, dt in enumerate((*split, done - issued)):
            fractions(start, p, p + dt, segment, i)
            p += dt
        prev_input = 0
        sv = []
        for d in order:
            launch, end, _ = al[d][k]
            sv.append(end - max(launch, g["prev"][d][k], prev_input))
            prev_input = end
        if prev_input <= stop and min(sv) > 0:
            stages.append([issued, prog, *sv])
    if not stages:
        raise ValueError("no contiguous PP matches")
    if (segment.sum(1) > 1.00001).any():
        raise ValueError("overlapping charged spans")
    return segment, np.asarray(stages)


def summary(name, segment, feed, start, cap):
    if feed.ndim != 2 or feed.shape[0] == 0 or feed.shape[1] < 16 or (feed.shape[1] - 7) % 9:
        raise ValueError("expected UTC samples with complete per-decoder records")
    rows = feed[:, 7::9]
    if not (rows.min() >= 0 and 0 < rows.max() <= cap):
        raise ValueError("invalid decoder capacity")
    ix = feed[:, 0] - start
    if not (np.all(ix == ix.astype(int)) and np.all(np.diff(ix) > 0) and
            0 <= ix[0] <= ix[-1] < len(segment)):
        raise ValueError("bad UTC sample clock")
    sp = segment[ix.astype(int)]
    keep = np.isclose(sp.sum(1), 1, atol=1e-5)
    if not np.allclose(sp[keep, 3], feed[keep, 1], atol=1e-5):
        raise ValueError("P0 service disagrees with feed clock")
    vacant = np.mean(1 - rows / cap, axis=1)
    for tag, valid in [
        ("matched", keep),
        ("queue5", keep & (feed[:, 3] >= 5)),
        ("queue1", keep & (feed[:, 3] >= 1)),
        ("queue0", keep & (feed[:, 3] == 0)),
        ("no_sample", keep & (feed[:, 2] == 0)),
    ]:
        if not valid.any():
            continue
        row = dict(name=name, cohort=tag, clock_s=len(segment),
                   joined_s=len(feed), covered_s=int(valid.sum()))
        for i, field in enumerate(["full", "partial", "empty", "service"]):
            row[field + "_s"] = round(sp[valid, i].sum(), 4)
            row[field + "_vacant_s"] = round(sp[valid, i] @ vacant[valid], 4)
        yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--feed", type=Path, required=True)
    p.add_argument("--limit", type=int, required=True)
    p.add_argument("--cap", type=int, required=True)
    p.add_argument("--stages", type=Path, required=True)
    args = p.parse_args()
    g = stages(args.name)
    segment, service = trace(g, args.limit)
    np.save(args.stages, service)
    rows = list(summary(args.name, segment, np.load(args.feed), g["A"], args.cap))
    if not rows:
        raise ValueError("no fully covered seconds")
    dump = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    dump.writeheader()
    dump.writerows(rows)


if __name__ == "__main__":
    main()
