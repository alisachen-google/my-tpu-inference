"""Estimate D-side local victim traffic at fixed request times.

Use retention53's logical page histories. This is an exclusive LRU host tier
with instantaneous promotion and eviction. A host read replaces a remote read,
not a device write. No page copies are performed and no raw rows are printed.
"""

from argparse import ArgumentParser
from collections import Counter, OrderedDict
import json
from pathlib import Path

from lrumodel29 import WINDOW
from retention53 import CAP, PAGE, tasks

HOST = 1_465_088
OVERLAP = 262_144
LARGER = 7_267_072


def simulate(
    group,
    device_tokens,
    host_tokens,
    *,
    skip_output=False,
    touch_delay=None,
    backlog_only=False,
):
    if (
        min(device_tokens, host_tokens) < 0
        or device_tokens % PAGE
        or host_tokens % PAGE
    ):
        raise ValueError("expected nonnegative whole-page budgets")
    cap = device_tokens // PAGE
    room = host_tokens // PAGE
    events = []
    for i, (r, *_) in enumerate(group):
        start = min(r[2], max(r[1], r[7] + 500_000))
        if touch_delay is not None:
            early = r[1] + touch_delay * 1e6
            if early < start:
                events.append((early, -1, i))
        events.extend(((start, 0, i), (r[3], 1, i)))
    pinned = Counter()
    hbm = OrderedDict()
    host = OrderedDict()
    stats = Counter()
    waiting = set()
    for now, end, i in sorted(events):
        r, pages, n, pick, age = group[i]
        if end == -1:
            has_backlog = bool(waiting)
            waiting.add(i)
            if backlog_only and not has_backlog:
                continue
            # Refresh at most the resident prefix, without locking, admission,
            # allocation, or access to the identity of future requests.
            limit = max(0, (int(r[4]) - WINDOW) // PAGE)
            available = 0
            for page in pages[:limit]:
                if page not in hbm and page not in pinned:
                    break
                available += 1
            moved = 0
            for page in reversed(pages[:available]):
                if page in hbm:
                    hbm.move_to_end(page)
                    moved += 1
            stats["early_checks"] += 1
            stats["early_hits"] += int(moved > 0)
            stats["early_pages"] += moved
            continue
        if not end:
            waiting.discard(i)
            limit = max(0, (int(r[4]) - WINDOW) // PAGE)
            assert limit <= n <= len(pages)
            prefix = reads = 0
            for page in pages[:limit]:
                if page in pinned or page in hbm:
                    assert not reads
                elif page in host:
                    reads += 1
                    when = host[page]
                    stats["after_client_start"] += int(when >= r[1])
                    stats["after_one_second"] += int(when >= r[1] + 1_000_000)
                    stats["reads_in_30s"] += int(now - when <= 30_000_000)
                    stats["reads_in_120s"] += int(now - when <= 120_000_000)
                else:
                    break
                prefix += 1
            total = -(-int(r[4]) // PAGE)
            stats["hbm_only_incoming"] += total - prefix + reads
            stats["incoming"] += total - prefix
            stats["reads"] += reads
            stats["hit_requests"] += int(reads > 0)
            stats["requests"] += 1
            stats["actual"] += r[11]
            for page in pages:
                hbm.pop(page, None)
                host.pop(page, None)
                pinned[page] += 1
            stats["overcommit"] += int(len(pinned) > cap)
        else:
            for j in range(len(pages) - 1, -1, -1):
                page = pages[j]
                assert pinned[page] > 0
                pinned[page] -= 1
                if not pinned[page]:
                    del pinned[page]
                    hbm[page] = j < n
        while hbm and len(hbm) + len(pinned) > cap:
            page, prompt = hbm.popitem(last=False)
            stats["evictions"] += 1
            stats["nonfull_prompt_victims"] += int(not prompt)
            if not room or (skip_output and not prompt):
                continue
            assert page not in host
            host[page] = now
            stats["writes"] += 1
            if len(host) > room:
                host.popitem(last=False)
    assert not waiting
    assert not pinned and stats["reads"] <= stats["writes"]
    return stats


def measure(groups, device, room, skip=False, *, delay=None, backlog_only=False):
    totals = Counter()
    for group in groups:
        totals.update(
            simulate(
                group,
                device,
                room,
                skip_output=skip,
                touch_delay=delay,
                backlog_only=backlog_only,
            )
        )
    return dict(totals)


def main():
    parser = ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("scratch", type=Path)
    parser.add_argument("events", type=Path)
    parser.add_argument("--touch", action="store_true")
    parser.add_argument("--backlog-only", action="store_true")
    args = parser.parse_args()
    if args.backlog_only and not args.touch:
        parser.error("--backlog-only needs --touch")
    groups, counts = tasks(args.name, args.scratch, args.events)
    print(json.dumps(dict(mapping=counts)), flush=True)
    if args.touch:
        for device in (CAP, LARGER):
            for delay in (None, 0.0, 1.0, 3.0):
                res = measure(
                    groups, device, 0, delay=delay, backlog_only=args.backlog_only
                )
                print(
                    json.dumps(
                        dict(
                            device=device,
                            delay=delay,
                            backlog_only=args.backlog_only,
                            **res,
                        )
                    ),
                    flush=True,
                )
        return
    for device, budget, skip in (
        (CAP, HOST - OVERLAP, False),
        (CAP, HOST - OVERLAP, True),
        (CAP, HOST, False),
        (LARGER, HOST - OVERLAP, False),
    ):
        result = measure(groups, device, budget, skip)
        print(
            json.dumps(dict(device=device, budget=budget, prompt_only=skip, **result)),
            flush=True,
        )


if __name__ == "__main__":
    main()
