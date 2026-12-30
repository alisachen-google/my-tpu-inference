"""Count concurrent requests during measured PP0 gaps in a one-hour trace.

Run inside the private data directory. Reuse the alignment and exclusions
from slot_pressure.py. A P queue sample describes the UTC second *at the
start* of a gap. D counters are averages within each second, integrated
over the portions that intersect those gaps. D statistics are conditional
on all workers having samples. Never infer a per-request wait from a counter.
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
from target_mix import extract
from turn_eviction import events, routes
from vacancy29 import ledger

PHASES = ("store_offer", "bootstrap", "admit")


def gaps(name, limit):
    cfg = Path(f"stall/{name}.collect.txt").read_text().split()
    with contextlib.redirect_stdout(io.StringIO()):
        saved = sys.argv
        sys.argv = ["stagewait", f"stall/{name}.prefill.gz", cfg[2], cfg[4]]
        try:
            g = runpy.run_path(str(Path(__file__).with_name("stagewait.py")))
        finally:
            sys.argv = saved
    order, idx, prev, al = (g[k] for k in ("ORDER", "idx", "prev", "al"))
    first, last = order[0], order[-1]
    samples = defaultdict(list)
    for t, _, q in g["BL"]:
        samples[int(t)].append(q)
    windows = defaultdict(list)
    eligible = 0
    width = limit + 2
    for k in g["R"]:
        if any(
            k - width not in idx[d]
            or idx[d][k] - idx[d][k - width] != width
            or any(k - i not in idx[d] for i in range(1, width))
            for d in order
        ):
            continue
        a = prev[first][k]
        if a < g["A"] or al[last][k - width][1] > a:
            continue
        depth = sum(al[last][k - i][1] > a for i in range(1, width))
        if depth > limit:
            continue
        eligible += 1
        b = al[first][k][0]
        if b <= a:
            continue
        windows["gaps"].append((a, b))
        data = samples[int(a)]
        key = "unknown" if not data else "low" if np.mean(data) < 5 else "high"
        windows[key].append((a, b))
        tail = min(b, al[last][k - limit][1]) if depth == limit else a
        if tail > a:
            windows["tail"].append((a, tail))
        if key == "low" and b > tail:
            windows["low_ex_tail"].append((max(tail, a), b))
    print("eligible launches", eligible)
    return windows


def integral(windows):
    """Cumulative union length on ordered nonoverlapping intervals."""
    v = np.array(windows)
    a, b = v.T
    assert np.all(a <= b) and np.all(b[:-1] <= a[1:] + 1e-8)
    ends = np.r_[0.0, (b - a).cumsum()]

    def at(t):
        k = np.searchsorted(a, t)
        return ends[k] - np.where(k, np.maximum(0, b[k - 1] - t), 0)

    return at, ends[-1]


def phases(q, room):
    # Each integer timestamp is a lower bound, given synchronized hosts.
    if room is None or any(
        int(room[k]["prompt"]) != q.prompt for k in ("bootstrap", "admit")
    ):
        return None
    t = np.array([room[k]["time"] - q.start for k in PHASES])
    assert np.all(np.diff(t) >= 0)
    return np.clip(t + np.array([0.0, 0.5, 1.0])[:, None], 0.0, q.ttft)


def client(name, folder):
    path = Path("perreq", name + ".jsonl")
    turns, omitted = extract(path)
    logged = events(folder)[0]
    route = routes(path, folder / "router.log")
    assert len({q.start for q in turns.values()}) == len(turns)
    table = ledger(turns, route, logged)
    data, unlinked, active = [], [], []
    midnight = min(x.start for x in turns.values()) // 86400 * 86400
    for q in turns.values():
        a, b = q.start - midnight, q.end - midnight
        assert 0 <= a < b < 86400 and a + q.ttft <= b + 0.001
        first = min(a + q.ttft, b)
        active.append((a, first, b))
        t = phases(q, table[q.start][1])
        if t is None:
            unlinked.append((a, first))
        else:
            data.append(
                np.column_stack(
                    (np.full(3, a), np.minimum(a + t, first), np.full(3, first))
                )
            )
    print(name, "timed", len(active), "linked", len(data), "omitted", dict(omitted))
    return np.array(data), np.array(unlinked).reshape((-1, 2)), np.array(active)


def occupancy(at, total, data, unknown, active):
    progress = at(data)
    low, mid, high = (progress[:, i] for i in range(3))
    lower = np.maximum(0, low[:, 1:] - high[:, :-1]).sum(axis=0)
    upper = (high[:, 1:] - low[:, :-1]).sum(axis=0)
    split = np.diff(mid, axis=1).sum(axis=0)
    other = np.diff(at(unknown), axis=1).sum()
    wait, generation = np.diff(at(active), axis=1).sum(axis=0)
    assert abs(wait - other - sum(split)) < 1e-5
    assert np.all(lower <= split + 1e-5) and np.all(split <= upper + 1e-5)
    return np.r_[split, other, generation, wait + generation] / total, np.stack(
        (lower, upper)
    ) / total


def counters(name, cap, extra):
    frames = []
    for role in roles(name):
        samples = defaultdict(list)
        for vals in dlogs(name, role):
            t, rows, full, win, alloc, pre, transfer, ready, live = vals
            assert t == int(t)
            # A blocked head at the row bound is a separate condition
            # from high page use. Transfer queues can also hold metadata.
            samples[int(t)].append(
                [
                    pre,
                    transfer,
                    ready,
                    rows,
                    pre > 0,
                    pre > 0 and live >= cap + extra,
                    pre > 0 and transfer >= cap + extra,
                    pre > 0 and rows >= cap,
                    pre > 0 and live < cap + extra and transfer < cap + extra,
                    full,
                    win,
                    alloc,
                    rows >= cap,
                    rows >= cap and ready > 0,
                    rows < cap and ready > 0,
                    rows < cap and ready == 0 and pre > 0,
                    rows < cap and ready == 0 and pre > 0 and live >= cap + extra,
                    rows < cap and ready == 0 and pre > 0 and live < cap + extra,
                    ready >= 4,
                ]
            )
        frames.append({t: np.mean(v, axis=0) for t, v in samples.items()})
    seconds = sorted(set.intersection(*(set(r) for r in frames)))
    if not seconds:
        return None, None
    return np.array(seconds), np.mean([[d[t] for t in seconds] for d in frames], axis=0)


def main(opts):
    np.set_printoptions(linewidth=190, suppress=True)
    name = opts.name
    d, u, a = client(name, opts.events / name)
    t, metrics = counters(name, opts.cap, opts.extra)
    g = gaps(name, opts.limit)
    start = a[:, 0].min()
    g["profile"] = [(start, start + 3600.0)]
    print(
        "time-weighted requests: to_offer, to_bootstrap, to_checkpoint, to_first, unlinked, generating, total"
    )
    print(
        "per D (sampled): pre, transfer, ready, rows, pre>0, pre&pool, pre&transfer-at-bound, pre&activecap, pre&neither, full, win, alloc, atcap, cap&ready, spare&ready, spare&empty&pre, of which at pool, below pool, ready>=4"
    )
    for key in ("profile", "gaps", "low", "low_ex_tail", "high", "unknown", "tail"):
        if not g[key]:
            continue
        at, total = integral(g[key])
        means, bounds = occupancy(at, total, d, u, a)
        print(key, round(total, 3), means.round(3), "bounds", bounds.round(3).tolist())
        if t is not None:
            secs = at(t + 1) - at(t)
            if secs.sum() > 0:
                print(
                    "D",
                    key,
                    round(secs.sum(), 3),
                    np.average(metrics, axis=0, weights=secs).round(3),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("name")
    parser.add_argument("cap", type=int)
    parser.add_argument("extra", type=int)
    parser.add_argument("--limit", type=int, default=12)
    main(parser.parse_args())
