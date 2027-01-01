"""Sensitivity of store replay to PP-supplied window geometry.

Never use actual future matches or recall outcomes to choose endpoints.
The three observed dimensions leave several possible endpoint lists.
Treat these as replays, not a recovery of unlogged layout or residency.
"""

import argparse
import contextlib
import csv
import sys
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import leaf_replay
from pp_store_gap import events
from pp_window_replay import compare
from storesize import STRIDE, WIN


def geometry(ends, window=WIN):
    assert ends and sorted(set(ends)) == list(ends)
    p = ends[-1]
    return (
        len(ends),
        sum(p - e < window for e in ends[:-1]),
        min(p, window) + sum(min(window, b - a) for a, b in zip(ends, ends[1:])),
    )


def solve(pages, w, near, slots, old, variant="latest", window=WIN, stride=STRIDE):
    if w == 1:
        assert not near and slots == min(window, pages)
        return [pages]
    if near >= w or not 0 < window <= pages or not stride:
        return None
    prefer = set(old)
    far = w - 1 - near

    def rank(e):
        if variant == "earliest":
            return e
        if variant == "latest":
            return -e
        return (int(e not in prefer), min((abs(e - y) for y in prefer), default=0), -e)

    @lru_cache(None)
    def solve_left(right, n, u, is_far):
        if not n:
            return () if u == 0 else None
        if not n <= u <= n * window or right < window + u:
            return None
        ceiling = min(pages - window, right - 1)
        if is_far:
            ceiling = min(ceiling, (right - 1) // stride * stride)
        if ceiling < window:
            return None
        # For a full-window contribution a previous end may be anywhere
        # to the left of the window. Check stride boundaries from either
        # side in addition to all inferred previous turn lengths.
        choices = set()
        if n - 1 <= u - window <= (n - 1) * window:
            limit = min(ceiling, right - window)
            if limit >= window:
                for lo in range(1, limit + 1, stride):
                    hi = min(lo + stride - 1, limit)
                    if hi < window:
                        continue
                    choices.update((max(lo, window), hi))
                    # A sub-window distance to the next earlier stride
                    # is only possible immediately after the boundary.
                    choices.update(range(max(lo, window), min(hi + 1, lo + window)))
                choices.update(v for v in prefer if window <= v <= limit)
        choices.update(range(max(window, right - window + 1), ceiling + 1))
        for e in sorted(choices, key=rank):
            extra = min(window, right - e)
            if not n - 1 <= u - extra <= (n - 1) * window:
                continue
            prev = solve_left(e, n - 1, u - extra, True)
            if prev is not None:
                return prev + (e,)
        return None

    options = list(combinations(range(max(window, pages - window + 1), pages), near))
    options.sort(key=lambda row: tuple(rank(y) for y in reversed(row)))
    for row in options:
        left = row[0] if row else pages
        prefix = solve_left(left, far, slots - window - (pages - left), False)
        if prefix is None:
            continue
        out = list(prefix + row + (pages,))
        assert geometry(out, window) == (w, near, slots)
        return out
    return None


def actual(n, run):
    push = {
        f["seq"]: f
        for t, e, f in events(Path("stall", n + ".p.live.txt"), "PP0")
        if e == "push_begun"
    }
    link = {}
    counts = Counter()
    for j, k in enumerate(("d", "d2")):
        stores = [
            f
            for t, e, f in events(Path("stall", n + "." + k + ".live.txt"), "TP0")
            if e == "store_push" and f["result"] == "stored"
        ]
        orders = [(i, v) for i, v in enumerate(run.calls[j]) if v[0] == "push"]
        assert len(orders) == len(stores)
        for f, (i, (_, branch, ends)) in zip(stores, orders):
            a = push.get(f["seq"])
            if not a:
                counts["unpaired"] += 1
                continue
            assert (
                a["sid"] == f["sid"]
                and a["len"] == f["len"]
                and len(branch) * 256 == int(a["len"])
            )
            got = int(f.get("windows", 0))
            w, b, u = [int(a[z]) for z in ("windows", "in_last_window", "swa_pages")]
            v = geometry(ends)
            counts.update(
                n=1,
                asked=w,
                installed=got,
                inferred=len(ends),
                sent_slots=u,
                inferred_slots=v[-1],
                mismatch=v != (w, b, u),
                retained=int(f.get("reason") == "already_held"),
            )
            link[j, i] = (w, b, u)
    return link, counts


def main(arg):
    writer = None
    for n in arg.names:
        with contextlib.redirect_stdout(sys.stderr):
            run = leaf_replay.load(n)
        link, counts = actual(n, run)
        orig = run.calls
        for mode in arg.variants:
            run.calls = [list(calls) for calls in orig]
            changed = failed = 0
            for (j, i), g in link.items():
                k, br, ends = orig[j][i]
                if geometry(ends) == g or mode == "old":
                    continue
                v = solve(len(br), *g, ends, mode)
                if not v:
                    failed += 1
                    continue
                changed += 1
                run.calls[j][i] = (k, br, v)
            print(
                n,
                mode,
                "changed",
                changed,
                "unresolved",
                failed,
                file=sys.stderr,
                flush=True,
            )
            if arg.dry:
                continue
            for r in compare(n, run, arg.control, arg.arm, arg.pages, arg.windows):
                v = dict(
                    mode=mode,
                    reconstructed=changed,
                    unresolved=failed,
                    unpaired=counts["unpaired"],
                    **{k: v for k, v in counts.items() if k != "unpaired"},
                    **r,
                )
                if writer is None:
                    writer = csv.DictWriter(
                        sys.stdout, fieldnames=list(v), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(v)
                sys.stdout.flush()
        del orig, run


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("arm", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--variants", nargs="+", default=["prior", "latest", "earliest"])
    p.add_argument("--pages", type=int, default=47520)
    p.add_argument("--windows", type=int, default=495)
    main(p.parse_args())
