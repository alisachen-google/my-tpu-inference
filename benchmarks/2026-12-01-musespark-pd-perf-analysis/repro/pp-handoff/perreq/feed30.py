"""Join PP0 intervals with sampled decode and client work using UTC seconds.

Aggregate only. Retain the temporal alignment across decoders, rather than
estimating the other decoder's state from unpaired marginal distributions.
"""

import argparse
import contextlib
import io
import runpy
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from dstat29 import dlogs, roles
from gap_clients30 import integral
from target_mix import extract


def prefill(name):
    cfg = Path(f"stall/{name}.collect.txt").read_text().split()
    saved = sys.argv
    with contextlib.redirect_stdout(io.StringIO()):
        sys.argv = ["stagewait", f"stall/{name}.prefill.gz", cfg[2], cfg[4]]
        try:
            g = runpy.run_path(str(Path(__file__).with_name("stagewait.py")))
        finally:
            sys.argv = saved
    head = g["ORDER"][0]
    a, b = g["A"], g["B"]
    times = np.arange(int(a), int(b))
    frames = g["F"][head]
    # A host launch before completion can overlap the previous launch.
    # Partition such spans by charging overlap only to that previous step.
    windows = []
    prev = -np.inf
    for t0, t1, _ in frames:
        assert t1 >= prev
        left = max(t0, prev, a)
        right = min(t1, b)
        if right > left:
            windows.append((left, right))
        prev = t1
    clock, _ = integral(windows)
    busy = clock(times + 1) - clock(times)
    assert np.all((busy >= -1e-6) & (busy <= 1.000001))
    queue = defaultdict(list)
    work = defaultdict(int)
    for t, n, q in g["BL"]:
        if a <= t < b:
            queue[int(t)].append(q)
            work[int(t)] += n
    print(
        "PP0",
        name,
        len(windows),
        "busy",
        round(busy.sum(), 2),
        "reported",
        sum(map(len, queue.values())),
        "seconds",
        len(times),
        len(queue),
        "with P samples",
    )
    return times, busy, queue, work


def occupancy(points, times):
    """Sum interval overlap with each [second, second+1) in times."""

    def after(events):
        ordered = np.sort(events)
        prefix = np.r_[0.0, np.cumsum(ordered)]

        def at(t):
            num = np.searchsorted(ordered, t, "right")
            return t * num - prefix[num]

        return at(times + 1) - at(times)

    starts, ends = np.asarray(points).T
    return after(starts) - after(ends)


def client(name, times):
    turns, omitted = extract(Path("perreq") / (name + ".jsonl"))
    assert not omitted
    midnight = min(t.start for t in turns.values()) // 86400 * 86400
    out = []
    for start, end in [
        (lambda t: t.start, lambda t: t.start + t.ttft),
        (lambda t: t.start + t.ttft, lambda t: t.end),
    ]:
        out.append(
            occupancy(
                [(start(x) - midnight, end(x) - midnight) for x in turns.values()],
                times,
            )
        )
    return np.column_stack(out)


def raw(name, cap, meta, pool):
    times, busy, queue, work = prefill(name)
    info = client(name, times)
    reports = []
    for role in roles(name):
        samples = defaultdict(list)
        for t, rows, full, win, allocated, pre, xf, ready, live in dlogs(name, role):
            assert 0 <= rows <= cap
            samples[int(t)].append(
                [
                    rows,
                    pre,
                    xf,
                    ready,
                    full,
                    win,
                    allocated,
                    pre > 0 and xf >= meta and live < pool and ready == 0,
                    live >= pool,
                ]
            )
        reports.append({t: np.mean(v, axis=0) for t, v in samples.items()})
    n = len(reports)
    rows = []
    for k, t in enumerate(times):
        if not all(t in s for s in reports):
            continue
        q = queue[t]
        rows.append(
            np.r_[
                t,
                busy[k],
                len(q),
                np.mean(q) if q else -1,
                work[t],
                info[k],
                np.concatenate([s[t] for s in reports]),
            ]
        )
    print("matched", len(rows), "servers", n)
    return np.array(rows)


def summary(p, cap, left, right, trim):
    """Each matched second is weighted by total idle slots for the whole deployment."""
    z = p[:, 7:].reshape(len(p), -1, 9)
    running, pre, transfer, ready, full = z.transpose(2, 0, 1)[:5]
    vacancies = cap - running
    w = vacancies.sum(1)
    keep = (p[:, 0] >= left + trim) & (p[:, 0] < right - trim)
    short = keep & (np.max(running, axis=1) < cap)
    if not short.any():
        return None
    observed = short & (p[:, 2] > 0)
    n = w[short].sum()

    def mean(v, mask=short):
        return np.average(v[mask], weights=w[mask]) if mask.any() else np.nan

    return dict(
        seconds=keep.sum(),
        matched_share=keep.sum() / (right - left - 2 * trim),
        partial_seconds=short.sum(),
        vacancies=w[keep].sum(),
        partial=n,
        partial_share=n / w[keep].sum(),
        p_busy=mean(p[:, 1]),
        reported=w[observed].sum() / n,
        p_queue=mean(p[:, 3], observed),
        p_queue_ge5=mean(p[:, 3] >= 5, observed),
        ttft=mean(p[:, 5]),
        generating=mean(p[:, 6]),
        transfers=mean(transfer.sum(1)),
        ready=mean(ready.sum(1)),
        prealloc=mean(pre.sum(1)),
        d_full=mean(full.mean(1)),
    )


def report(name, p, cap):
    from decoder_gaps import sec

    a, b = map(sec, Path(f"stall/{name}.collect.txt").read_text().split()[2:5:2])
    assert b > a and p[0, 0] >= a and p[-1, 0] < b
    for trim in (0, 300):
        if b - a > 2 * trim:
            values = summary(p, cap, a, b, trim)
            if values is not None:
                print(trim, " ".join(f"{k}={v:.4f}" for k, v in values.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("cap", type=int)
    ap.add_argument("meta", type=int)
    ap.add_argument("pool", type=int)
    ap.add_argument("out", type=Path)
    p = ap.parse_args()
    data = raw(p.name, p.cap, p.meta, p.pool)
    np.save(p.out, data)
    report(p.name, data, p.cap)
