"""Check the same store operations against the current and candidate sources."""

import argparse
import random
from array import array
from collections import Counter
from pathlib import Path

from replay107 import load


def value(x):
    if x is None:
        return None
    if hasattr(x, "new_pages"):
        return (x.first_new_page, x.new_pages, x.window, x.checkpoints, x.window_reads)
    return (x.pages, x.window)


def state(store):
    # Include the eviction clock on each page and all in-flight markers.
    todo = [
        (scope, page)
        for scope, roots in store._roots.items()
        for page in roots.values()
    ]
    out = []
    while todo:
        scope, x = todo.pop()
        out.append(
            (
                scope,
                x.digest,
                x.page_id,
                x.depth,
                x.stamp,
                x.pins,
                x.window_pins,
                x.window,
                x.landing,
                x.window_landing,
                x in store._leaves,
                x in store._spares,
            )
        )
        todo.extend((scope, c) for c in x.children.values())
    return (
        sorted(out),
        store._window_refs,
        store.counters(),
        store.has_pins(),
        store._clock,
    )


def trial(modules, seed, ps, w, stride, n):
    rng = random.Random(seed)
    stores = [
        m.StageLayoutStore(
            page_size=ps,
            pages=30,
            window_pages=w,
            windows=6 if w else 0,
            resume_stride_pages=stride,
        )
        for m in modules
    ]
    counts = Counter()
    pending = []
    pins = []
    bag = []
    for i in range(n):
        if bag and rng.random() < 0.37:
            tokens = rng.choice(bag)
        else:
            prompt = [
                v
                for v in [
                    rng.choice([-102, 4, 8, 19]) for _ in range(rng.randint(1, 15))
                ]
                for _ in range(ps)
            ]
            if ps > 1 and rng.random() < 0.1:
                del prompt[-rng.randint(1, ps - 1) :]
            tokens = rng.choice(
                [lambda x: array("q", x), lambda x: array("i", x), list, tuple]
            )(prompt)
            bag = bag[-35:] + [tokens]
        scope = rng.choice([None, "S", ("a", 0)])
        x = rng.random()
        if x < 0.43 and len(tokens) % ps == 0:
            # Walk the exact same object before the complete path is required.
            if rng.random() < 0.68:
                assert value(stores[0].match(scope, tokens)) == value(
                    stores[1].match(scope, tokens)
                )
                counts["look_before_reserve"] += 1
            window = bool(w and rng.random() < 0.82)
            ends = sorted(
                set(
                    i
                    for i in range(1, len(tokens) // ps)
                    if window and rng.random() < 0.35
                )
            )
            assert (
                len({s.holds(scope, tokens, with_window=window) for s in stores}) == 1
            )
            result = [
                s.reserve(scope, tokens, with_window=window, window_ends=ends)
                for s in stores
            ]
            assert value(result[0]) == value(result[1])
            if result[0] is not None:
                pending.append(result)
            counts["reserve"] += 1
        elif x < 0.70 and pending:
            group = pending.pop(rng.randrange(len(pending)))
            name = "abort" if rng.random() < 0.29 else "commit"
            for s, g in zip(stores, group):
                getattr(s, name)(g)
            counts[name] += 1
        elif x < 0.79 and pins:
            for s, g in zip(stores, pins.pop(rng.randrange(len(pins)))):
                s.unpin(g)
            counts["unpin"] += 1
        elif x < 0.86 and len(tokens) % ps == 0:
            assert (
                len({s.retain(scope, tokens, with_window=bool(w)) for s in stores}) == 1
            )
            counts["retain"] += 1
        else:
            pair = [s.match(scope, tokens) for s in stores]
            assert value(pair[0]) == value(pair[1])
            if pair[0] and rng.random() < 0.5:
                for s, g in zip(stores, pair):
                    s.pin(g)
                pins.append(pair)
                counts["pin"] += 1
            counts["match"] += 1
        assert stores[0].explain(scope, tokens) == stores[1].explain(scope, tokens)
        if i % 7 == 0:
            assert stores[0].explain("else", tokens) == stores[1].explain(
                "else", tokens
            )
            assert stores[0].explain(scope, tokens) == stores[1].explain(scope, tokens)
        assert state(stores[0]) == state(stores[1])
    for group in pins:
        for s, g in zip(stores, group):
            s.unpin(g)
    for group in pending:
        for s, g in zip(stores, group):
            s.abort(g)
    for s in stores:
        s.clear()
    assert state(stores[0]) == state(stores[1])
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("--steps", type=int, default=1200)
    a = p.parse_args()
    ms = [load("old", a.old), load("new", a.new)]
    counts = Counter()
    for seed in (11, 83471, 413):
        for ps in (1, 4, 37, 256):
            for w, stride in ((0, 0), (1, 0), (4, 0), (8, 12)):
                counts.update(trial(ms, seed, ps, w, stride, a.steps))
    print(counts)
