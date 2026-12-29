"""Replay TPU decode page pressure with observed assignments, arrivals and finishes.
The page LRU omits SWA tombstones, host hits and radix leaf granularity.
Input files are private, as in burstrooms29. Save only aggregated results.
"""

import itertools
from collections import Counter, OrderedDict, defaultdict

import numpy as np

import kvcauses as K
from aligned29 import NAMES
from sourcemix29 import observed

PAGE = 256
CAP = 6614784
# Logical reclaimed bytes from the TP8 shape check, prior to XLA allocations.
RECOVER = 5_209_325_568
NARROW = 7_267_072


def capacity(ratio):
    return int(RECOVER // (4096 + 14336 * ratio) // PAGE) * PAGE


WINDOW = 2047


def records(name):
    turns, prev, rows, info, pick = observed(name)
    families = defaultdict(list)
    timeline = [[], []]
    new = 0
    for key, q in sorted(turns.items(), key=lambda i: i[1].start):
        r = rows[key]
        if r is None:
            continue
        h = info.get(key)
        n = q.prompt // PAGE
        src = ()
        common = 0
        if h:
            for k, p in families[key[2]]:
                t = K.shared(info[k]["h"], h["h"]) * 64
                match = min(n, len(p), int(t * q.prompt / h["in"]) // PAGE)
                if match > common:
                    common = match
                    src = p
        reserve = max(n, (q.prompt + q.output - 1 + PAGE - 1) // PAGE)
        pages = src[:common] + tuple(range(new, new + reserve - common))
        new += reserve - common
        if h:
            families[key[2]].append((key, pages[:n]))
        a, age = prev.get(key, (None, -1))
        p = rows.get(a)
        same = p is not None and p[0] == r[0]
        timeline[r[0]].append((r, pages, n, pick(r), age if same else -1))
    return timeline


def replay(tasks, limit, offset, retain=False):
    events = []
    for i, (r, *_) in enumerate(tasks):
        # The D store offer is logged to seconds, just after allocation. Bound it
        # within client timestamps even when a first token is very fast.
        start = min(r[2], max(r[1], r[7] + offset * 1e6))
        events.extend(((start, 0, i), (r[3], 1, i)))
    cache = OrderedDict()
    pinned = Counter()
    cap = limit // PAGE
    stats = []
    for _, end, i in sorted(events):
        r, pages, n, pick, age = tasks[i]
        if not end:
            hi = max(0, (int(r[4]) - WINDOW) // PAGE)
            lo = 0
            while lo < hi:
                mid = (lo + hi) // 2
                if pages[mid] in cache or pages[mid] in pinned:
                    lo = mid + 1
                else:
                    hi = mid
            remote = (r[4] + PAGE - 1) // PAGE - lo
            for page in pages:
                cache.pop(page, None)
                pinned[page] += 1
            if pick:
                stats.append(
                    (
                        r[4],
                        r[5],
                        r[14],
                        r[13] // PAGE,
                        age,
                        r[11],
                        remote,
                        len(pinned),
                        r[0],
                        r[1],
                    )
                )
        else:
            for j in range(len(pages) - 1, -1, -1):
                page = pages[j]
                if pinned[page] == 1:
                    del pinned[page]
                    if j < n or retain:
                        cache[page] = None
                else:
                    pinned[page] -= 1
        while cache and len(cache) + len(pinned) > cap:
            cache.popitem(last=False)
    assert not pinned
    return np.array(stats)


def summarize(a, b, c):
    y = a[:, 2]
    x = a[:, 6]
    larger = b[:, 6]
    assert np.array_equal(a[:, 9], b[:, 9]) and np.array_equal(b[:, 9], c[:, 9])
    print("true, model, high, ratio, pressured, actual/model large, TP, FN, FP")
    print(
        *(int(v) for v in (y.sum(), x.sum(), larger.sum())),
        round(np.corrcoef(x, y)[0, 1], 3),
        int((a[:, 7] * 256 > CAP).sum()),
        (y >= 256).sum(),
        (x >= 256).sum(),
        ((x >= 256) & (y >= 256)).sum(),
        ((x < 256) & (y >= 256)).sum(),
        ((x >= 256) & (y < 256)).sum(),
    )
    keep = (y >= 256) & (a[:, 1] < 8192)
    print(
        "observed/model/large/combined, predicted Δ, Δ tied to observed misses, big to small"
    )
    for label, mask in [
        ("all", y >= 0),
        ("small", keep),
        ("other or unknown", keep & (a[:, 4] < 0)),
        ("<20", keep & (a[:, 4] >= 0) & (a[:, 4] < 20)),
        ("20:120", keep & (a[:, 4] >= 20) & (a[:, 4] < 120)),
        ("120+", keep & (a[:, 4] >= 120)),
        ("recall", keep & (a[:, 5] > 0)),
        ("nonrecall", keep & (a[:, 5] == 0)),
    ]:
        delta = np.minimum(x[mask], y[mask]) - np.minimum(larger[mask], y[mask])
        print(
            label,
            len(x[mask]),
            *(int(z[mask].sum()) for z in (y, x, larger, c[:, 6], x - larger)),
            int(delta.sum()),
            int((mask & (y >= 256) & (x >= 256) & (larger < 256)).sum()),
        )

    print(
        "Same decoder and <8192 fresh, prompt >=65536. Lower age, requests, large receives, incoming and recalled pages on those receives, modeled savings"
    )
    edges = [0, 5, 20, 60, 120, np.inf]
    for lo, hi in itertools.pairwise(edges):
        selected = (
            (a[:, 0] >= 65536) & (a[:, 1] < 8192) & (a[:, 4] >= lo) & (a[:, 4] < hi)
        )
        long = selected & (y >= 256)
        print(
            lo,
            int(selected.sum()),
            int(long.sum()),
            int(y[long].sum()),
            int(y[long & (a[:, 5] == 1)].sum()),
            int((x[long] - larger[long]).sum()),
        )


def study(n, opts=((0.5, False),)):
    t = records(n)
    for ofs, retain in opts:
        print(
            n,
            ofs,
            retain,
            CAP,
            CAP + capacity(1 / 16),
            NARROW + capacity(1 / 32),
            flush=True,
        )

        def arm(cap, ofs=ofs, retain=retain):
            return np.vstack([replay(task, cap, ofs, retain) for task in t])

        a = arm(CAP)
        b = arm(CAP + capacity(1 / 16))
        c = arm(NARROW + capacity(1 / 32))
        summarize(a, b, c)
        np.savez(n + f".final_lru{ofs:.1f}{int(retain)}.npz", a=a, b=b, c=c)


if __name__ == "__main__":
    import sys

    study(NAMES[int(sys.argv[1])], [(float(sys.argv[2]), bool(int(sys.argv[3])))])
