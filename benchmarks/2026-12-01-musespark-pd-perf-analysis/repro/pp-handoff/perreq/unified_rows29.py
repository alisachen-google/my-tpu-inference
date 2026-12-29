"""Recover aggregate attention work per unified prefill launch.

Inputs are the Dec 29 unified_prefill29 JSON and matching client export.
Assume one partial request at a time, page-aligned cuts, a continuation on
each next launch until its last chunk, and completions ordered by first token.
Use no PP timings, model slopes or fitted costs to assign work.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from target_mix import extract

PAGE = 256


def verify_order(lo, stop, left, carry, hit, scheduled, rows, p, n, bounds):
    """Count paths using counts and ordered completions within fixed segments.

    At a pass boundary the aggregate uncompleted length and hit count follow
    by conservation. An outstanding partial has at least one page. Discard
    paths which lose a previous partial without a suitable final row.
    """
    cp, cn, ch, cs = [np.r_[0, np.cumsum(v)] for v in (p, n, hit, scheduled)]

    def state(j, m):
        return (
            int(ch[j] - ch[lo] + left - (cp[m] - cp[bounds[lo]])),
            int(cs[j] - cs[lo] + carry - (cn[m] - cn[bounds[lo]])),
        )

    paths = {int(bounds[lo]): 1}
    for j in range(lo, stop):
        following = Counter()
        selected = False
        for m, count in paths.items():
            old, done = state(j, m)
            for outgoing in [0, 1]:
                other = int(m + rows[j] - outgoing)
                if other > bounds[stop]:
                    continue
                ctx, partial = state(j + 1, other)
                if not outgoing and (ctx or partial):
                    continue
                if outgoing and (
                    partial < PAGE or partial % PAGE or ctx < 0 or ctx % PAGE
                ):
                    continue
                if (
                    done
                    and not (outgoing and ctx == old and partial > done)
                    and not any(n[z] > done and p[z] == old for z in range(m, other))
                ):
                    continue
                following[other] += count
                if m == bounds[j] and other == bounds[j + 1]:
                    selected = True
        assert selected and following
        paths = following
    return paths[bounds[stop]]


def reconstruct(source, profile):
    data = json.loads(source.read_text())
    turns, omitted = extract(profile)
    assert len(turns) == 4493 and omitted == {"incomplete": 1}
    q = sorted(turns.values(), key=lambda v: v.start + v.ttft)
    first = np.array([v.start % 86400 + v.ttft for v in q])
    p = np.array([v.prompt - v.new for v in q])
    n = np.array([v.new for v in q])
    assert np.all(p % PAGE == 0)

    def col(k):
        return np.array([v[k] for v in data])

    start = col("t")
    span = col("wall_span")
    end = start + span / 1000
    assert np.all(np.diff(end) > 0)
    # Find a first-pass assignment from the nearest prefill completions.
    # Independently count every ordered segmentation between anchors.
    assign = np.searchsorted((end[1:] + end[:-1]) / 2, first)
    bounds = np.searchsorted(assign, np.arange(len(start) + 1))
    rows = col("rows")
    new = col("new")
    hit = col("prefix")
    out = rows - np.diff(bounds)
    assert np.all(out >= 0)
    gaps = np.flatnonzero(out > 1)
    err, stop = map(int, gaps[:2])
    assert (err, stop) == (1092, 3312)
    # Locate the failed response without assuming any token count for it.
    failed = []
    with profile.open() as lines:
        for line in lines:
            record = json.loads(line)
            meta = record["metadata"]
            latency = (
                (record.get("metrics") or {}).get("time_to_first_token") or {}
            ).get("value")
            if meta["benchmark_phase"] == "profiling" and not latency:
                failed.append(meta["request_end_ns"] / 1e9 % 86400)
    assert (
        len(failed) == 1
        and abs(failed[0] - end[err]) < 0.025
        and bounds[err] == bounds[err + 1]
    )
    positions = np.arange(len(start))
    ok = (positions < stop) & (positions != err)
    # The next closed boundary permits working backwards across the good
    # rows after the error. Neither the failed pass nor the drain is used.
    anchor = int(np.flatnonzero((out == 0) & (positions > err))[0])
    assert anchor < stop

    def by_step(v):
        return np.bincount(assign, weights=v, minlength=len(start))

    def residual(totals, finished):
        value = np.cumsum(totals - by_step(finished)).astype(np.int64)
        value[err:] -= value[anchor]
        return value

    ctx = residual(hit, p)
    partial = residual(new, n)
    assert np.all((ctx[:stop] >= 0) & (ctx[:stop] % PAGE == 0))
    assert np.all((partial[:stop] >= 0) & (partial[:stop] % PAGE == 0))
    assert np.array_equal(out[ok] == 1, partial[ok] > 0)
    for lo, hi in ((0, err), (err + 1, stop)):
        paths = verify_order(
            lo,
            hi,
            ctx[lo - 1] if lo else 0,
            partial[lo - 1] if lo else 0,
            hit,
            new,
            rows,
            p,
            n,
            bounds,
        )
        print("interval, ordered solutions", lo, hi, paths)
        assert paths == 1

    def pairs(context, length):
        return length * (context + length / 2)

    def before(x):
        return np.r_[0, x[:-1]]

    # Sum of attention work for completed rows plus the change in work
    # already performed on an unfinished row.
    work = pairs(ctx, partial)
    total = by_step(pairs(p, n)) + work - before(work)
    assert np.all(total[ok] > 0)
    prefix = hit + before(ctx) + before(partial)
    solo = ok & (rows == 1)
    assert np.array_equal(pairs(prefix[solo], new[solo]), total[solo])
    assert np.all(new[ok] <= 8192) and np.all(col("host")[ok] <= hit[ok])
    print(
        "kept, completed turns, excluded error and tail steps, closed anchor",
        int(ok.sum()),
        int(bounds[stop]),
        1,
        len(start) - stop,
        anchor,
    )
    print(
        "pre-anchor partial prefix and new after excluded error", ctx[err], partial[err]
    )
    print(
        "single rows, continuations",
        int(solo.sum()),
        int((solo & (before(partial) > 0)).sum()),
    )
    print(
        "first token minus nearest end, p1 median p99",
        np.percentile(first - end[assign], [1, 50, 99]),
    )
    return SimpleNamespace(
        mask=ok,
        strict=ok & ((positions < err) | (positions > anchor)),
        t=start,
        end=end,
        bucket=col("bucket"),
        host=col("host"),
        rows=rows,
        new=new,
        work=total,
        ms=col("ms"),
        span=span,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("unified", type=Path)
    ap.add_argument("client", type=Path)
    args = ap.parse_args()
    reconstruct(args.unified, args.client)
