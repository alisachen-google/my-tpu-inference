"""Compare recorded PP0 queue time with the bootstrap and checkpoint interval.

One first-admission record per engine request. Require prompt and fresh counts,
the client's first token window, bootstrap time compatible with elapsed queue
time, and uniqueness in both directions. The first PP0 checkpoint comes after
scheduling. Engine event timestamps have 1-second precision. Only requests with
at least 4,096 fresh tokens have a recompute diagnostic in these runs.
"""

import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from target_mix import extract
from turn_eviction import events, routes
from vacancy29 import ledger, recover


def admissions(path):
    table = defaultdict(list)
    seen = set()
    with path.open() as lines:
        for line in lines:
            pos, time, stage, _, rid, prompt, _prefix, left, wait, loaded = line.split()
            if stage != "0" or rid in seen:
                continue
            seen.add(rid)
            table[int(prompt), int(left)].append(
                (int(pos), float(time), float(wait), int(loaded))
            )
    return table


def join_diagnostics(name, root):
    path = root / (name + ".r28")
    folder = root / "ex29-final-events" / name
    turns, _ = extract(path)
    rooms, _, _ = events(folder)
    mapping = routes(path, folder / "router.log")
    mapping.update(recover(path, folder, turns, mapping, rooms))
    table = ledger(turns, mapping, rooms)
    first = admissions(root / "ewave29" / (name + ".recomp.tsv"))
    degrees = Counter()
    join = defaultdict(list)
    for k, q in turns.items():
        if q.new < 4096:
            continue
        _, r = table[q.start]
        if not r:
            continue
        boot = r["bootstrap"]["time"] % 86400
        cut = r["admit"]["time"] % 86400
        for record in first[q.prompt, q.new]:
            pos, t, w, _loaded = record
            if not q.start % 86400 - 1 <= t <= (q.start + q.ttft) % 86400:
                continue
            if not boot <= t <= cut:
                continue
            if abs(t - boot - w) > 1.051:
                continue
            join[k].append(record)
            degrees[pos] += 1
    return turns, table, join, degrees


def report(name, root):
    turns, table, join, degrees = join_diagnostics(name, root)
    groups = defaultdict(list)
    for k, q in turns.items():
        if q.new < 4096:
            continue
        group = "large" if q.new >= 65536 else "other"
        if len(join[k]) != 1 or degrees[join[k][0][0]] != 1:
            groups["miss-" + group].append((q.new, q.ttft))
            continue
        _, room = table[q.start]
        _pos, _t, w, loaded = join[k][0]
        boot = min(q.start + q.ttft, max(q.start, room["bootstrap"]["time"] + 0.5))
        before = boot - q.start
        # Clipping isn't applied to the remainder. Subsecond rounding can
        # make individual residuals slightly negative.
        remaining = q.ttft - before - w
        point = (q.new, q.ttft, before, w, remaining, loaded)
        groups["matched"].append(point)
        groups[group].append(point)
        groups[group + ("-initial" if k[1] == 0 else "-repeat")].append(point)
        if group == "other":
            groups[group + ("-loaded" if loaded else "-local")].append(point)
    print(
        name,
        "n, sum new, mean new, TTFT, pre-boot, recorded queue, residual, loaded, sum wait, median wait",
    )
    for key, points in sorted(groups.items()):
        print(
            key,
            len(points),
            sum(v[0] for v in points),
            *[round(mean(x), 3) for x in zip(*points)],
            *[
                round(f(v[3] for v in points), 2)
                for f in (sum, median)
                if len(points[0]) > 3
            ],
        )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        report(name, Path.cwd())
