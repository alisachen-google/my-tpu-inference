"""Compare two real store implementations over seeded overlapping pushes and offers."""
from array import array
from collections import deque
import random
import sys

from offer_miss_cost import load


def pair(a, b):
    assert a == b, (a, b)
    return a


def main(parent, candidate):
    rng = random.Random(3359)
    stores = [load(tree, f"store{i}").StageLayoutStore(
        page_size=16, pages=1024, window_pages=4, windows=52,
        resume_stride_pages=16) for i, tree in enumerate((parent, candidate))]
    pins = deque()
    sessions = [tuple(range(i*32, i*32+rng.randint(6, 31))) for i in range(36)]
    hits = aborted = writes = 0

    def lookup(scope, ids):
        results = [s.match(scope, ids) for s in stores]
        pair(*[None if m is None else (m.pages, m.window, m.end.digest) for m in results])
        pair(*[s.explain(scope, ids) for s in stores])
        pair(*[s.holds(scope, ids, with_window=True) for s in stores])
        return results

    for step in range(10000):
        while pins and pins[0][0] <= step:
            _, matches = pins.popleft()
            for store, match in zip(stores, matches):
                store.unpin(match)
        i = rng.randrange(len(sessions))
        scope = (None, str(i % 3))
        pages = sessions[i]
        if rng.random() < .45:
            pages = pages[:rng.randrange(1, len(pages)+1)] + (10000+step,)
        if rng.random() < .55:
            sessions[i] = pages
        raw = [v for v in pages for _ in range(16)]
        ids = array("q", raw) if step % 2 else raw
        results = lookup(scope, ids)
        if results[0] is not None:
            hits += 1
            if rng.random() < .35:
                for s, m in zip(stores, results):
                    s.pin(m)
                pins.append((step+8, results))
        if step % 3 == 0:
            lookup((None, "other"), ids)
        if step % 5 and not pair(*[s.retain(scope, ids, with_window=True) for s in stores]):
            ends = list(range(4, len(pages), 8))
            writes_in_progress = [s.reserve(scope, ids, with_window=True, window_ends=ends) for s in stores]
            pair(*[None if v is None else (v.first_new_page, v.new_pages, v.window, v.checkpoints,
                                           v.window_reads, v.end.digest) for v in writes_in_progress])
            if writes_in_progress[0] is not None:
                # A fresh object forces a partial hash while the branch is landing.
                lookup(scope, ids[:])
                abort = step % 19 == 0
                for s, v in zip(stores, writes_in_progress):
                    (s.abort if abort else s.commit)(v)
                writes += 1
                aborted += int(abort)
                lookup(scope, ids)
        pair(*[(s.used_pages, s.used_windows, s.stats) for s in stores])
    for _, matches in pins:
        for s, m in zip(stores, matches):
            s.unpin(m)
    for s in stores:
        assert not s.has_pins() and s.stats["evicted_pages"] and hits and aborted
        s.clear()
    print("10000 sequences matched", "hits", hits, "writes", writes, "aborts", aborted,
          "evicted pages", stores[0].stats["evicted_pages"])


if __name__ == "__main__":
    main(*sys.argv[1:])
