"""Segment-compressed replay of prefix replacement policies.

The compact index groups successive page ids with identical request
membership. Every eviction can split a group at any page, and the simulator
never uses future accesses to set priority. Synthetic ids stay private.
"""

from collections import Counter, OrderedDict
from bisect import bisect_left
import argparse
from pathlib import Path
import json
import os

from lrumodel29 import PAGE, WINDOW
from retention53 import tasks, CAP


def compact(group):
    ends = set()
    spans = []
    for row, pages, prompt, _, age in group:
        start = min(row[2], max(row[1], row[7] + 500_000))
        limit = max(0, (row[4] - WINDOW) // PAGE)
        total = -(-row[4] // PAGE)
        assert limit <= prompt <= len(pages)
        seq = []
        b = 0
        for i, p in enumerate(pages):
            if i and (i in (prompt, limit) or p != pages[i - 1] + 1):
                seq.append((pages[b], pages[i - 1] + 1))
                b = i
        if pages:
            seq.append((pages[b], pages[-1] + 1))
        for lo, hi in seq:
            ends.add(lo)
            ends.add(hi)
        spans.append((row[1], start, row[3], limit, total, prompt, row[11], seq))
    ends = sorted(ends)
    sizes = [b - a for a, b in zip(ends, ends[1:])]
    timeline = []
    for *row, seq in spans:
        path = [
            i
            for lo, hi in seq
            for i in range(bisect_left(ends, lo), bisect_left(ends, hi))
        ]
        assert len(path) == len(set(path))
        lens = [0]
        for i in path:
            lens.append(lens[-1] + sizes[i])
        limit, total, prompt, actual = row[3:]
        assert limit in lens and prompt in lens
        timeline.append(
            (
                row[0],
                row[1],
                row[2],
                lens.index(limit),
                total,
                lens.index(prompt),
                actual,
                path,
            )
        )
    return sizes, timeline


def score(
    data,
    capacity,
    delay=1.0,
    *,
    touch=False,
    queue=False,
    history=False,
    output=False,
    backlog=True,
    verify=False,
):
    sizes, timeline = data
    events = []
    for i, (client, start, end, *_) in enumerate(timeline):
        early = client + delay * 1e6
        if (touch or queue) and early < start:
            events.append((early, -1, i))
        events.extend(((start, 0, i), (end, 1, i)))
    cap = capacity // PAGE
    mem = 0
    pinned = Counter()
    used = 0
    bins = [OrderedDict() for _ in range(8)]
    resident = {}
    waiting = {}
    refs = Counter()
    counted = set()
    stats = Counter()
    for now, kind, i in sorted(events):
        client, start, end, limit, total, prompt, actual, path = timeline[i]
        if kind == -1:
            active = []
            if waiting or not backlog:
                stats["early"] += 1
                for a in path[:limit]:
                    x = resident.get(a)
                    if x is None and not pinned[a]:
                        break
                    active.append(a)
                    if queue:
                        refs[a] += 1
                    if x is not None:
                        room, amt = x
                        if queue and not room & 4:
                            del bins[room][a]
                            room |= 4
                            bins[room][a] = amt
                            resident[a] = room, amt
                        if amt < sizes[a]:
                            break
                if touch:
                    # Match-end stamps the deepest node slightly older.
                    for a in reversed(active):
                        if a in resident:
                            bins[resident[a][0]].move_to_end(a)
            waiting[i] = active
            continue
        if kind == 0:
            seen = waiting.pop(i, ())
            if queue:
                for a in seen:
                    refs[a] -= 1
                    if refs[a] == 0:
                        del refs[a]
            prefix = 0
            for a in path[:limit]:
                amt = resident[a][1] if a in resident else sizes[a] if pinned[a] else 0
                prefix += amt
                if history and amt == sizes[a]:
                    counted.add(a)
                if amt < sizes[a]:
                    break
            stats["incoming"] += total - prefix
            stats["actual"] += actual
            stats["requests"] += 1
            stats["large"] += int(total - prefix >= 256)
            for a in path:
                if a in resident:
                    room, amt = resident.pop(a)
                    del bins[room][a]
                    mem -= amt
                if not pinned[a]:
                    mem += sizes[a]
                    used += sizes[a]
                pinned[a] += 1
            stats["overcommit"] += int(used > cap)
        else:
            for j in range(len(path) - 1, -1, -1):
                a = path[j]
                assert pinned[a] > 0
                pinned[a] -= 1
                if pinned[a]:
                    continue
                del pinned[a]
                used -= sizes[a]
                room = (
                    4 * int(refs[a] > 0)
                    + 2 * int(a in counted)
                    + int(output and j < prompt)
                )
                bins[room][a] = sizes[a]
                resident[a] = (room, sizes[a])
        if mem > cap:
            for room, bucket in enumerate(bins):
                if mem <= cap:
                    break
                while bucket and mem > cap:
                    a = next(iter(bucket))
                    size = bucket[a]
                    drop = min(mem - cap, size)
                    mem -= drop
                    stats["evicted"] += drop
                    if room & 4:
                        stats["waiting_evicted"] += drop
                    if drop < size:
                        resident[a] = (room, size - drop)
                        bucket[a] = size - drop
                    else:
                        del resident[a]
                        del bucket[a]
                        counted.discard(a)
        if verify:
            assert mem == used + sum(x[1] for x in resident.values())
            assert used == sum(sizes[a] for a in pinned)
            assert not (set(resident) & set(pinned))
            assert len(resident) == sum(map(len, bins))
            for a, (room, sz) in resident.items():
                assert 0 < sz <= sizes[a] and sz == bins[room][a]
                assert bool(room & 4) == bool(refs[a])
    assert not pinned and not waiting and not refs and not used
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("cache", type=Path)
    p.add_argument("events", type=Path)
    p.add_argument("--capacity", type=int, nargs="+", default=[CAP])
    p.add_argument(
        "--reuse",
        action="store_true",
        help="Reuse the private compact index for the same inputs.",
    )
    args = p.parse_args()
    os.umask(0o077)
    store = args.cache / (args.run + ".compressed66.json")
    if args.reuse and store.exists():
        groups = json.loads(store.read_text())
    else:
        source, _ = tasks(args.run, args.cache, args.events)
        groups = [compact(g) for g in source]
        store.write_text(json.dumps(groups, separators=(",", ":")))
    cases = [
        {},
        {"touch": True},
        {"queue": True},
        {"history": True},
        {"output": True},
        {"history": True, "output": True},
        {"queue": True, "output": True},
        {"queue": True, "history": True},
        {"queue": True, "history": True, "output": True},
    ]
    for cap in args.capacity:
        for opt in cases:
            ret = Counter()
            for g in groups:
                ret.update(score(g, cap, **opt))
            if not opt:
                base = ret["incoming"]
            print(
                json.dumps(
                    dict(
                        cap=cap,
                        opts=opt,
                        saved=round((1 - ret["incoming"] / base) * 100, 3),
                        **ret,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
