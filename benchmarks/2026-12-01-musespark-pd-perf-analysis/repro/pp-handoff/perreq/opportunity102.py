"""An optimistic lower bound on FULL receipts for a fixed D arrival stream.

A segment describes pages with identical sharing across all input paths.
Active prompt pages have one compulsory copy even across concurrent arrivals.
Private output grows on the original reservation schedule and disappears at
completion. On idle pages, an interval from last release to next request
saves one incoming page per retained page. Retention can be partial, any
page may be dropped and all future references are known. This cannot run
online. It is only a bound within the replay's input and occupancy model.
"""

import argparse
import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path

from page_events98 import REAL, WIN, events


def arrange(group):
    sizes, rows = group
    seen = set()
    ready = set()
    active = Counter()
    end = {}
    private = {}
    intervals = []
    mandatory = []
    paths = {}
    n = Counter()
    count = 0
    for tick, (_, i, k, pos) in enumerate(sorted(events(rows))):
        _, _, _, p, o, actual, path = rows[i]
        a = p // REAL
        if k == 0:
            total = (p + REAL - 1) // REAL
            lim = max(0, (p - WIN) // REAL)
            n["forced"] += total - lim
            n["requests"] += 1
            n["wanted"] += total
            n["actual"] += actual
            private[i] = total - a
            count += private[i]
            used = 0
            parents = []
            for seg in path:
                if used == a:
                    break
                new = used + sizes[seg]
                assert new <= a and (new <= lim or used >= lim)
                width = sizes[seg]
                parents.append(seg)
                if used < lim:
                    if seg not in seen:
                        n["first"] += width
                    elif seg not in ready:
                        n["pending"] += width
                    elif active[seg]:
                        n["shared"] += width
                    else:
                        assert end[seg] < tick
                        intervals.append((end[seg], tick, width))
                        n["optional"] += width
                if not active[seg]:
                    count += width
                active[seg] += 1
                seen.add(seg)
                used = new
            assert used == a and len(set(parents)) == len(parents)
            paths[i] = parents
        elif k in (1, 2):
            if k == 1:
                ready.update(paths[i])
            growth = (pos + 16 + REAL - 1) // REAL - a
            assert growth >= private[i]
            count += growth - private[i]
            private[i] = growth
        else:
            count -= private.pop(i)
            for seg in paths.pop(i):
                active[seg] -= 1
                if not active[seg]:
                    count -= sizes[seg]
                    end[seg] = tick
        assert count >= 0
        mandatory.append(count)
    assert count == 0 and not paths and not private and not any(active.values())
    assert n["wanted"] == sum(
        n[k] for k in ("forced", "first", "pending", "optional", "shared")
    )
    return n, mandatory, intervals


def minimum_loss(room, intervals):
    """Maximize saved unit pages with integer, time-varying slot capacity.

    On an overflow, discard the latest ending of all current optional
    intervals. Each page has unit reward. Exchanging any earlier-ending
    discard for this one is feasible: all candidates fit at prior ticks,
    and the earlier-ending page occupies no extra future tick.
    """
    assert min(room) >= 0
    add = defaultdict(list)
    for a, b, m in intervals:
        assert 0 <= a < b < len(room) and m > 0
        add[a].append((b, m))
    retained = lost = hits = 0
    ends = Counter()
    heap = []
    for t, cap in enumerate(room):
        complete = ends.pop(t, 0)
        retained -= complete
        hits += complete
        for b, m in add.get(t, ()):
            if not ends[b]:
                heapq.heappush(heap, -b)
            ends[b] += m
            retained += m
        while retained > cap:
            b = -heap[0]
            assert b > t
            drop = min(ends[b], retained - cap)
            lost += drop
            retained -= drop
            ends[b] -= drop
            if not ends[b]:
                heapq.heappop(heap)
        assert 0 <= retained <= cap
    assert not retained and hits + lost == sum(x[2] for x in intervals)
    return lost


def resident_all(mandatory, intervals):
    delta = Counter()
    for a, b, m in intervals:
        delta[a] += m
        delta[b] -= m
    peak = held = 0
    for t, m in enumerate(mandatory):
        held += delta[t]
        peak = max(peak, held + m)
    assert held == 0
    return peak


def one(group, caps):
    n, mandatory, gaps = arrange(group)
    lower = n["forced"] + n["first"] + n["pending"]
    peak = resident_all(mandatory, gaps)
    n["uncapped_floor"] = lower
    n["active_peak"] = max(mandatory)
    n["all_peak"] = peak
    for c in caps:
        assert c % REAL == 0
        cap = c // REAL
        if max(mandatory) > cap:
            n[str(c)] = None
            continue
        n[str(c)] = lower + minimum_loss([cap - m for m in mandatory], gaps)
        if peak <= cap:
            assert n[str(c)] == lower
    return dict(n)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument(
        "--caps", nargs="+", type=int, default=[6614784, 7261184, 7637760, 8849408]
    )
    args = p.parse_args()
    for path in args.paths:
        for worker, g in enumerate(json.loads(path.read_bytes())):
            x = one(g, args.caps)
            print(json.dumps(dict(run=path.stem, worker=worker, **x)), flush=True)
