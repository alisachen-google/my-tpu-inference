"""Use identical host allocation calls on independent CPU workers.

Measure the slowest local allocation during each round. No TPU or Gloo
time. Uses the real static storage dispatch and both page allocators.
"""

import argparse
import gc
import multiprocessing as mp
import os
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from host105 import Pools, implementation, load, stats


def cpu_ids():
    result = {}
    for i in sorted(os.sched_getaffinity(0)):
        here = Path(f"/sys/devices/system/cpu/cpu{i}/topology")
        if not (here / "core_id").exists():
            return []
        key = tuple(
            (here / k).read_text().strip() for k in ("physical_package_id", "core_id")
        )
        result.setdefault(key, i)
    return list(result.values())


def worker(rank, config, bar, shared, fn, ids, sizes):
    if len(ids) >= config.workers:
        os.sched_setaffinity(0, {ids[rank]})
    try:
        g = np.frombuffer(shared, dtype=np.int64).reshape(
            config.workers, len(sizes), config.repeat + 6, len(fn)
        )
        state = Pools(1_048_576)
        orders = list(permutations(range(len(fn))))
        for i, n in enumerate(sizes):
            for rep in range(config.repeat + 6):
                ref = None
                for j in orders[rep % len(orders)]:
                    implementation.alloc_extend_vectorized_cpu = fn[j]
                    bar.wait(60)
                    el, loc, swa = state.one(n + 32768, 32768)
                    g[rank, i, rep, j] = el
                    if ref is None:
                        ref = loc, swa
                    else:
                        assert torch.equal(ref[0], loc) and torch.equal(ref[1], swa)
    except BaseException:
        bar.abort()
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--other", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--repeat", type=int, default=36)
    a = p.parse_args()
    torch.set_num_threads(1)
    gc.disable()
    ids = cpu_ids()
    sizes = [2115, 4096, 65536, 131137, 262144, 600000, 848366]
    fn = [load(a.parent, "base")]
    if a.other:
        fn.append(load(a.other, "other"))
    fn.append(implementation.alloc_extend_vectorized_cpu)
    ctx = mp.get_context("fork")
    bar = ctx.Barrier(a.workers)
    g = ctx.RawArray("q", len(sizes) * a.workers * (a.repeat + 6) * len(fn))
    pool = [
        ctx.Process(target=worker, args=(rank, a, bar, g, fn, ids, sizes))
        for rank in range(a.workers)
    ]
    for h in pool:
        h.start()
    for h in pool:
        h.join()
    assert all(h.exitcode == 0 for h in pool)
    z = np.frombuffer(g, dtype=np.int64).reshape(
        a.workers, len(sizes), a.repeat + 6, len(fn)
    )
    assert z.min() > 0
    print(
        "ranks", a.workers, "distinct cores", len(ids) >= a.workers, "rounds", a.repeat
    )
    for n, x in zip(sizes, z[:, :, 6:].max(axis=0)):
        print(n, *[stats(t) for t in x.T])


if __name__ == "__main__":
    main()
