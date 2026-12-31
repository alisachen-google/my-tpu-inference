"""Compare two AgentX profiles in their shared time and supported decode shapes.

Use stable30 samples with --exclude-ambiguous. Match disjoint episodes, not
individual steps. Routing, transfer pressure and hardware remain uncontrolled.
Prompt lengths approximate KV lengths because generated tokens are omitted.
By default require overlapping real time. For comparisons of different periods,
--elapsed-time aligns each profile to its first request. Such a comparison is
descriptive only. It cannot control for time of day or cluster conditions.
"""

import argparse
import heapq
from collections import defaultdict
from pathlib import Path

import numpy as np

from paired_rows30 import intervals
from stable30 import routed
from target_mix import extract


def summary(rows, left, right, decoders, chips):
    complete = [r for r in rows if left < r.end <= right]
    inside = [r for r in complete if left <= r.start]
    seconds = right - left
    load = (
        sum(max(0, min(right, r.end) - max(left, r.start + r.ttft)) for r in rows)
        / seconds
        / decoders
    )
    rates = [r.rate for r in complete if r.rate > 0]
    full = [r.rate for r in inside if r.rate > 0]
    return np.array(
        [
            seconds,
            len(complete),
            len(inside),
            sum(r.total for r in complete) / chips / seconds,
            sum(r.output for r in complete) / chips / seconds,
            np.mean([r.ttft for r in complete]),
            np.percentile(rates, 10),
            np.percentile(full, 10),
            load,
        ]
    )


def distributions(data, groups, midnight):
    """Find the live client prompt vector at each episode's median time."""
    out = {}
    for w, streams in groups.items():
        times = sorted(
            (t.start + t.ttft - midnight, t.end - midnight, t.prompt)
            for t in streams
            if t.end > t.start + t.ttft
        )
        active = []
        pos = 0
        for idx in sorted(np.flatnonzero(data[:, 0] == w), key=lambda i: data[i, 1]):
            t = data[idx, 1]
            while pos < len(times) and times[pos][0] <= t:
                heapq.heappush(active, times[pos][1:])
                pos += 1
            while active and active[0][0] <= t:
                heapq.heappop(active)
            sizes = tuple(sorted(r for _, r in active))
            assert len(sizes) == data[idx, 2] and sum(sizes) == data[idx, 3]
            out[idx] = sizes
    assert len(out) == len(data)
    return out


def match(rows, contexts, *, seconds, total, peak, worker=False):
    """Greedy by prompt distance first, with neither timing result as a feature."""
    left, right = rows
    x, y = contexts
    groups = defaultdict(list)
    for j, z in enumerate(right):
        groups[z[2]].append(j)
    edges = []
    for i, z in enumerate(left):
        for j in groups[z[2]]:
            b = right[j]
            age = abs(z[1] - b[1])
            delta = abs(z[3] - b[3])
            if age > seconds or delta > total or (worker and z[0] != b[0]):
                continue
            distances = [abs(a - b) for a, b in zip(x[i], y[j], strict=True)]
            if peak is not None and max(distances) > peak:
                continue
            edges.append((sum(distances), delta, age, i, j))
    assigned, used = set(), set()
    for _, _, _, i, j in sorted(edges):
        if i in assigned or j in used:
            continue
        assigned.add(i)
        used.add(j)
        yield i, j


def report(a, b, tag):
    if not len(a):
        print(tag, 0)
        return
    d = a - b
    print(
        tag,
        len(a),
        "abs time and prompt",
        np.median(abs(d[:, [1, 3]]), axis=0).round(1),
        "median ms A",
        np.median(a[:, 4:8], axis=0).round(4),
        "B",
        np.median(b[:, 4:8], axis=0).round(4),
        "A-B",
        np.median(d[:, 4:8], axis=0).round(4),
        "A slower",
        round(np.mean(d[:, 4] > 0), 4),
    )


def boundaries(rows, elapsed):
    """Keep absolute clock bounds until after matching a client to device time."""
    start = [min(r.start for r in a) for a in rows]
    stop = [max(r.end for r in a) for a in rows]
    if elapsed:
        span = min(t - s for s, t in zip(start, stop, strict=True))
        bounds = [(s, s + span) for s in start]
    else:
        bounds = [(max(start), min(stop))] * len(rows)
    if min(t - s for s, t in bounds) <= 600:
        raise ValueError("Need more than 600 s within each aligned interval")
    return bounds


def main(p):
    rows = []
    for name in p.names:
        t, omitted = extract(Path("perreq", name + ".jsonl"))
        assert t and not omitted
        rows.append(list(t.values()))
    windows = boundaries(rows, p.elapsed_time)
    if p.elapsed_time:
        print("Elapsed-time alignment only. Wall clock and cluster load can differ.")
    print(
        "seconds completed inside total/chip output/chip ttft p90 inside-p90 active/D"
    )
    for trim in (0, 300):
        for name, vals, (lo, hi) in zip(p.names, rows, windows, strict=True):
            print(
                name,
                trim,
                summary(vals, lo + trim, hi - trim, p.decoders, p.chips)
                .round(4)
                .tolist(),
            )
    sets = []
    vectors = []
    for name, (lo, hi) in zip(p.names, windows, strict=True):
        g, day = routed(name, p.events, [], timed_routes=p.timed_routes)
        assert len(g) == p.decoders and day <= lo < hi <= day + 86400
        cycles = np.load(p.folder / (name + ".stable.npy"))
        active = cycles[
            (cycles[:, 1] >= lo - day)
            & (cycles[:, 1] + cycles[:, 4] / 1000 <= hi - day)
        ]
        assert len(active) > 0
        data = intervals(active, minimum=p.minimum)
        vectors.append(distributions(data, g, day))
        if p.elapsed_time:
            data[:, 1] -= lo - day
        sets.append(data)
        print(name, "cycles episodes", len(active), len(data))
    for seconds, total, peak in [
        (300, 65536, None),
        (300, 65536, 65536),
        (180, 32768, 32768),
    ]:
        for worker in (False, True):
            pair = list(
                match(
                    sets,
                    vectors,
                    seconds=seconds,
                    total=total,
                    peak=peak,
                    worker=worker,
                )
            )
            if not pair:
                print("no matches", seconds, total, peak, worker)
                continue
            i, j = zip(*pair)
            a, b = sets[0][list(i)], sets[1][list(j)]
            tag = f"dt{seconds} sum{total} max{peak} worker{int(worker)}"
            report(a, b, tag)
            for n in sorted(set(a[:, 2].astype(int))):
                sel = a[:, 2] == n
                report(a[sel], b[sel], tag + " row" + str(n))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("names", nargs=2)
    parser.add_argument("--minimum", type=int, default=5)
    parser.add_argument("--decoders", type=int, default=2)
    parser.add_argument("--chips", type=int, default=12)
    parser.add_argument(
        "--elapsed-time",
        action="store_true",
        help="Align profile starts for separate-period diagnostics",
    )
    parser.add_argument("--timed-routes", action="store_true")
    main(parser.parse_args())
