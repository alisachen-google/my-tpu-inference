"""Estimate a PP decoder's extra prefix matches with an exclusive host tier.

Pass an AgentX export and a directory containing router.log and offload events
as described by turn_eviction.py. Use the trusted public-trace index accepted
by kvcauses.py. The fit is a sensitivity analysis. The two pools are modeled
as a single LRU hierarchy. Dynamic allocation, running requests, admission
order, partial page buffers, exact tokenization and write latency differ on
the server. No generated tokens or private request contents are printed.
"""

import argparse
from collections import OrderedDict, defaultdict
import json
from pathlib import Path

import kvcauses as K
from turn_eviction import routes, events, checked, prior_rows

PAGE = 256


def ordered(profile, folder, page, routes_only=False):
    mapping = routes(profile, folder / "router.log")
    rooms, _, _ = events(folder)
    reqs = prior_rows(profile)
    trace = K.Trace()
    family = defaultdict(list)
    ids = {}
    fresh = 0
    items = []
    for line in profile.open():
        m = json.loads(line)["metadata"]
        t = trace.entry(m)
        if t is None or "h" not in t or not t["in"]:
            continue
        ids[m["request_start_ns"] / 1e9] = (m["source_trace_id"], t)
    for q in sorted(reqs.values(), key=lambda x: x.start):
        d = (
            ((mapping[q.start]["decision"], None) if mapping.get(q.start) else None)
            if routes_only
            else checked(mapping, rooms, q, page)
        )
        if d is None or q.start not in ids:
            continue
        worker, room = d
        key, e = ids[q.start]
        n = q.prompt // page
        shared = 0
        branch = ()
        for h, pages in family[key]:
            common = min(
                n,
                len(pages),
                int(K.shared(h, e["h"]) * 64 * q.prompt / e["in"]) // page,
            )
            if common > shared:
                shared, branch = common, pages
        pages = tuple(branch[:shared]) + tuple(range(fresh, fresh + n - shared))
        family[key].append((e["h"], pages))
        fresh += n - shared
        items.append(
            (
                worker,
                q,
                (q.start if routes_only else room["store_offer"]["time"]),
                pages,
            )
        )
    print(
        "routed", len(items), "of", len(reqs), "decoders", len(set(i[0] for i in items))
    )
    return items


def replay(items, device, spare, window):
    # A new page is counted once in the device hierarchy. Touch root last
    # so suffix pages are always the first to leave that request.
    cap = (device + spare) // PAGE
    lru = defaultdict(OrderedDict)
    n = remote = prompts = evicted = 0
    for worker, q, _, pages in items:
        cache = lru[worker]
        timed = q.phase == "profiling"
        if timed:
            n += 1
            keep = max(len(pages) - window, 0)
            if keep and pages[keep - 1] not in cache:
                lo, hi = 0, keep
                while lo < hi:
                    mid = (lo + hi) // 2
                    if pages[mid] in cache:
                        lo = mid + 1
                    else:
                        hi = mid
                keep = lo
            remote += len(pages) - keep
            prompts += len(pages)
        for page in reversed(pages):
            cache[page] = None
            cache.move_to_end(page)
        while len(cache) > cap:
            cache.popitem(last=False)
            if timed:
                evicted += 1
    return n, prompts, remote, evicted


def main():
    p = argparse.ArgumentParser()
    p.add_argument("profile", type=Path)
    p.add_argument("dir", type=Path)
    p.add_argument("--device", type=int, nargs="+", default=[6614784, 5767168, 4718592])
    p.add_argument(
        "--extra", type=int, nargs="+", default=[0, 602368, 1202944, 1465088, 2930176]
    )
    p.add_argument("--window", type=int, default=8)
    p.add_argument(
        "--routes-only",
        action="store_true",
        help="When server events are disabled, order the matched routes by client start instead of offer.",
    )
    a = p.parse_args()
    assert a.extra[0] == 0 and min(a.device) > 0 and min(a.extra) >= 0 and a.window >= 0
    items = ordered(a.profile, a.dir, PAGE, a.routes_only)
    for kind, order in (
        ("start" if a.routes_only else "offer", lambda row: (row[2], row[1].start)),
        ("completion", lambda row: row[1].end),
    ):
        ordered_items = sorted(items, key=order)
        for cap in a.device:
            z = [replay(ordered_items, cap, s, a.window) for s in a.extra]
            n, p, r, w = z[0]
            assert n > 0 and r > 0
            print(
                kind,
                cap,
                "requests pages estimated_remote evictions",
                n,
                p,
                r,
                w,
                "saved pages and %",
                [
                    (s, r - q[2], round(100 * (r - q[2]) / r, 2))
                    for s, q in zip(a.extra[1:], z[1:])
                ],
                flush=True,
            )


if __name__ == "__main__":
    main()
