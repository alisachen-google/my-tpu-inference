"""Time the actual stage store at the measured depth of each prompt.

Use generated tokens. Build one representative real store per combination of
(resumable, stored, landing), with a window at the deepest resumable position.
No server, worker communications, TPU, original tokens, or global store replay.
"""

import argparse
import gc
import importlib.util
import os
import random
import sys
import time
from array import array
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

MODULE = Path("sglang_tpu/disaggregation/decode_dram_offload/stage_layout_store.py")
PAGE = 256
SCOPE = (None, None)


def load(label, checkout):
    spec = importlib.util.spec_from_file_location(label, checkout / MODULE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def tree(m, source, r, s, l):
    store = m.StageLayoutStore(
        page_size=PAGE, pages=max(s + l + 1, 2), window_pages=8, windows=2
    )
    if s == 0 and l == 0:
        store.commit(store.reserve(SCOPE, array("q", [-7]) * PAGE))
    if r:
        store.commit(store.reserve(SCOPE, source[: r * PAGE], with_window=True))
    if s > r:
        store.commit(store.reserve(SCOPE, source[: s * PAGE]))
    if l:
        assert store.reserve(SCOPE, source[: (s + l) * PAGE]) is not None
    return store


def query(store, source, p, trace):
    start = time.perf_counter_ns()
    # Include the caller's array slice. Return all fields used by the offer.
    prompt = source[: p * PAGE]
    match = store.match(SCOPE, prompt)
    stats = store.explain(SCOPE, prompt) if trace else None
    marker = time.perf_counter_ns()
    if match is not None:
        store.pin(match)
        ids = match.pages
        window = match.window
        store.unpin(match)
    else:
        ids = window = []
    finish = time.perf_counter_ns()
    return [(marker - start) / 1e6, (finish - start) / 1e6], (ids, window, stats)


def run(shard, args, groups, max_p):
    if args.cores:
        os.sched_setaffinity(0, {args.cores[shard]})
    gc.disable()
    modules = [load("previous", args.parent), load("proposed", args.patch)]
    source = array("q", [19, 13, 1, 50123]) * ((max_p + 1) * PAGE // 4)
    rng = random.Random(1809 + shard)
    result = []
    for m in modules:
        t = tree(m, source, 12, 35, 0)
        for p in (512, 1024, 2048, 128):
            query(t, source, p, True)
    for q, ((r, s, l), examples) in enumerate(groups):
        stores = [tree(m, source, r, s, l) for m in modules]
        for i, p in examples:
            values = np.empty((args.rounds, 2, 2))
            for k in range(args.rounds):
                order = [0, 1]
                rng.shuffle(order)
                a, b = order
                values[k, a], x = query(stores[a], source, p, args.trace)
                values[k, b], y = query(stores[b], source, p, args.trace)
                assert x == y and len(x[0]) == r
                if args.trace:
                    assert x[2] == dict(
                        stored_pages=s, landing_pages=l, resumable_pages=r
                    )
            result.append((i, values))
        assert stores[0].stats == stores[1].stats
        del stores
        if q % 32 == 31:
            gc.collect()
    return result


def cpu_ids():
    physical = {}
    for n in sorted(os.sched_getaffinity(0)):
        p = Path("/sys/devices/system/cpu") / f"cpu{n}" / "topology"
        if not (p / "core_id").exists():
            return []
        physical.setdefault(
            tuple(
                (p / f).read_text().strip() for f in ["physical_package_id", "core_id"]
            ),
            n,
        )
    return list(physical.values())


def main(args):
    y = np.load(args.rows)
    lengths = defaultdict(list)
    for i, (p, r, s, l) in enumerate(y.tolist()):
        if p >= 0:
            lengths[r, s, l].append((i, p))
    shards = [[] for _ in range(args.workers)]
    loads = [0] * args.workers
    for key, x in sorted(lengths.items(), key=lambda kv: -sum(p for _, p in kv[1])):
        for j in range(0, len(x), 100):
            examples = x[j : j + 100]
            slot = int(np.argmin(loads))
            shards[slot].append((key, examples))
            loads[slot] += sum(p for _, p in examples) + key[1] * 2
    args.cores = cpu_ids()[args.first_core : args.first_core + args.workers]
    if len(args.cores) < args.workers:
        args.cores = []
    values = np.full((len(y), args.rounds, 2, 2), np.nan)
    with ProcessPoolExecutor(args.workers) as ex:
        futures = [
            ex.submit(run, i, args, s, int(max(y[:, 0]))) for i, s in enumerate(shards)
        ]
        for task in futures:
            for i, stats in task.result():
                assert np.isnan(values[i]).all()
                values[i] = stats
    selected = y[:, 0] >= 0
    assert np.isfinite(values[selected]).all()
    np.save(args.out, values)
    for mask in [
        selected,
        selected & (y[:, 2] == 0),
        selected & (y[:, 1] > 0),
        selected & (y[:, 1] == y[:, 0]),
    ]:
        v = np.median(values[mask, :, :, 0], axis=1)
        if not len(v):
            continue
        print(
            len(v),
            np.round(v.mean(0), 5),
            np.round(np.percentile(v, [50, 90, 99], axis=0).T, 4).tolist(),
            "total",
            np.round(v.sum(0) / 1000, 3),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["parent", "patch", "rows", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--first-core", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--trace", action=argparse.BooleanOptionalAction, default=True)
    main(p.parse_args())
