"""Relate measured TP8 target cycles to client-side active stream sets.

Inputs are collected locally. Each cycle spans the latest target start on
eight execution tracks to the next target start. Filter an entire guard
interval around every client stream boundary. Cross-check membership against
the compiled program ID without printing request IDs or inputs.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from phase_tail30 import route_index
from pjrt_submission29 import normalized
from target_mix import extract, p90
from turn_eviction import routes


def routed(name, events, omitted_intervals=None, *, timed_routes=False):
    profile = Path("perreq", name + ".jsonl")
    turns, omitted = extract(profile)
    meta = json.loads(Path("stall", name + ".digest.json").read_text())
    assert not omitted and meta["output_error"] == 0 and len(turns) == meta["good"]
    assert abs(p90(list(turns.values())) - meta["p90"]) < 0.011
    midnight = min(t.start for t in turns.values()) // 86400 * 86400
    assert max(t.end for t in turns.values()) < midnight + 86400
    from pp_route_bracket import bounded_routes

    resolver = bounded_routes if timed_routes else routes
    mapping = resolver(profile, events / name / "router.log")
    roles = route_index(events / name)
    groups = defaultdict(list)
    for t in turns.values():
        k = mapping.get(t.start)
        if k:
            groups[roles[k["decision"]]].append(t)
    for rows in groups.values():
        rows.sort(key=lambda t: t.start + t.ttft)
    missing = [t for t in turns.values() if not mapping.get(t.start)]
    if omitted_intervals is not None:
        # A room can be ambiguous if a drain truncated the correlation's
        # assignment records. Omit its entire request on every worker.
        omitted_intervals.extend(
            (t.start - midnight, t.end - midnight) for t in missing
        )
    elif any(t.rate > 0 for t in missing):
        raise ValueError("Rated stream without unambiguous worker")
    print(
        "routed",
        sum(map(len, groups.values())),
        "ambiguous routes",
        len(missing),
        flush=True,
    )
    return groups, midnight


def boundaries(rows, midnight):
    events = []
    for t in rows:
        if t.end > t.start + t.ttft:
            events.append((t.start + t.ttft - midnight, 1, t.prompt))
            events.append((t.end - midnight, -1, -t.prompt))
    b = np.array(sorted(events))
    states = b[:, 1:].cumsum(0)
    assert np.all(states >= 0) and np.all(states[-1] == 0)
    return b[:, 0] * 1e6, states.astype(np.int64)


def strength(program, seconds, logs):
    """Count seconds where both program and reported rows were constant.

    Each full scheduler second needs two observations. Do not infer a mapping
    for ambiguous programs such as one padded shape serving many live sizes.
    """
    samples = defaultdict(Counter)
    if not len(seconds):
        return samples
    first = np.r_[0, np.nonzero(np.diff(seconds))[0] + 1]
    for i, j in zip(first, np.r_[first[1:], len(seconds)]):
        rows = logs.get(int(seconds[i]), [])
        if (
            j - i >= 40
            and np.ptp(program[i:j]) == 0
            and len(rows) >= 2
            and len(set(rows)) == 1
        ):
            samples[int(program[i])][rows[0]] += 1
    return samples


def programs(t, tr, log):
    import re

    logs = defaultdict(list)
    for line in log:
        match = re.search(
            r"(\d\d):(\d\d):(\d\d).*?TP0 .*?Decode batch, #running-req: (\d+)", line
        )
        if match:
            h, mi, s, rows = map(int, match.groups())
            logs[3600 * h + 60 * mi + s].append(rows)
    ix = tr[:, 0, 3] > 0
    votes = strength(t[ix], tr[ix, 0, 3] // 1000000, logs)
    labels = {
        key: next(iter(v))
        for key, v in votes.items()
        if len(v) == 1 and sum(v.values()) >= 5
    }
    print(
        "program observations by rows", {k: dict(v) for k, v in sorted(votes.items())}
    )
    if not labels:
        raise ValueError("No supported programs")
    return labels


def cycles(stub, rows, midnight, guard, log):
    tr, _, _, k, _, _, u, ok = normalized(str(stub))
    a = tr[:, :, 2].max(1)
    b = tr[:, :, 3].max(1)
    c = tr[:, :, 0].max(1)
    d = tr[:, :, 1].max(1)
    i = np.flatnonzero(ok[:-1] & ok[1:])
    j = i + 1
    first, last = a[i], a[j]
    delta = last - first
    assert np.all(delta > 0)
    ts, values = boundaries(rows, midnight)
    before = np.searchsorted(ts, first - guard * 1e3, "right") - 1
    after = np.searchsorted(ts, last + guard * 1e3, "right") - 1
    use = (before == after) & (before >= 0) & (values[before, 0] > 0) & (delta < 100000)
    use &= (k[i] == k[j]) & (u[i] == u[j])
    with log.open() as source:
        labels = programs(u, tr, source)
    worker_rows = np.zeros(len(tr), dtype=int)
    for program_id, r in labels.items():
        worker_rows[u == program_id] = r
    live = values[before, 0]
    count = int(use.sum())
    use &= worker_rows[i] == live
    print("active sets with verified row count", int(use.sum()), "of", count)
    nr, tok = values[before[use]].T
    ii, jj = i[use], j[use]
    target = (b[ii] - a[ii]) / 1000
    draft = (d[jj] - c[jj]) / 1000
    ms = delta[use] / 1000
    pause = ms - target - draft
    assert np.all(target > 0) and np.all(draft > 0) and np.all(pause >= -1e-6)
    t0 = a[ii] / 1e6
    return np.column_stack([t0, nr, tok, ms, target, draft, pause, k[ii], u[ii]])


def report(a):
    # Imported model program IDs may be different on different workers.
    for r in sorted(set(a[:, 1].astype(int))):
        z = a[a[:, 1] == r]
        if len(z) < 100:
            continue
        key, count = Counter(z[:, 8].astype(int)).most_common(1)[0]
        print(
            "row",
            r,
            "n",
            len(z),
            "top",
            key,
            round(count / len(z), 3),
            "median length / total / target / draft / transitions",
            np.median(z[:, 2:7], axis=0).round(3),
            "p90 ms",
            round(np.quantile(z[:, 3], 0.9), 3),
        )


def by_bin(rows, al, width):
    for r in sorted(set(rows[:, 1].astype(int))):
        z = rows[rows[:, 1] == r]
        b = (z[:, 2] // width).astype(int)
        for bucket in sorted(set(b)):
            v = z[b == bucket]
            if len(v) < 500:
                continue
            nseconds = len(set(v[:, 0].astype(int)))
            avg = v[:, 3:7].mean(0)
            print(
                "group",
                r,
                bucket,
                len(v),
                nseconds,
                *avg.round(3),
                round(np.quantile(v[:, 3], 0.9), 3),
                round(al * 1000 / avg[0], 1),
            )


def exclude(rows, intervals, guard_ms):
    """Reject any target cycle touching an ambiguous request plus both guards."""
    if not intervals:
        return rows
    bounds = np.asarray(intervals, dtype=float)
    assert np.all(bounds[:, 1] >= bounds[:, 0]) and guard_ms >= 0
    start, end = np.sort(bounds, axis=0).T
    before = np.searchsorted(end, rows[:, 0] - guard_ms / 1e3, "left")
    after = np.searchsorted(start, rows[:, 0] + (guard_ms + rows[:, 3]) / 1e3, "right")
    assert np.all(before <= after)
    return rows[before == after]


def main(p):
    omitted_intervals = [] if p.exclude_ambiguous else None
    groups, midnight = routed(
        p.name, p.events, omitted_intervals, timed_routes=p.timed_routes
    )
    kept = []
    for worker, rows in sorted(groups.items()):
        stub = p.name + (".decode" if not worker else f".decode{worker + 1}")
        arr = cycles(
            p.cache / stub, rows, midnight, p.guard_ms, p.log / (stub + ".dlogs")
        )
        if omitted_intervals:
            eligible = len(arr)
            arr = exclude(arr, omitted_intervals, p.guard_ms)
            print("cycles with only known routes", len(arr), "of", eligible)
        report(arr)
        kept.append(np.column_stack((np.full(len(arr), worker), arr)))
    stacked = np.concatenate(kept)
    by_bin(stacked[:, 1:], p.al, p.width)
    if p.save_local:
        # Private per-cycle records for subsequent analysis.
        np.save(p.save_local, stacked)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("events", type=Path)
    ap.add_argument("cache", type=Path)
    ap.add_argument("name")
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--guard-ms", type=float, default=100)
    ap.add_argument("--al", type=float, default=4.05)
    ap.add_argument("--width", type=int, default=131072)
    ap.add_argument("--save-local", type=Path)
    ap.add_argument(
        "--exclude-ambiguous",
        action="store_true",
        help="Omit cycles touching any unrouted request on all replicas.",
    )
    ap.add_argument("--timed-routes", action="store_true")
    main(ap.parse_args())
