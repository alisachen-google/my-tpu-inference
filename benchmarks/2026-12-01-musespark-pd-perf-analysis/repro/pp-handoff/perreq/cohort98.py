"""Paired CPU sweep. Output per-request page counts only to private scratch.

The numbered splits use the current two-pool budget. Wide and combined assume
the larger pool from an earlier draft loader. Measured32 uses the aligned
row count from a static run and repriced64 estimates sizing before alignment.
"""

import argparse
import json
import multiprocessing
from pathlib import Path

import torch

from dual98 import fixture, replay
from scan98 import POOLS

SHAPES = {str(k): POOLS[k] for k in (16, 32, 64)}
SHAPES.update(
    wide=(7658240, 477184),
    combined=(8849408, 137216),
    measured32=(7267072, 225280),
    repriced64=(7643648, 118784),
)


def run(job):
    path, worker, shape, ps = job
    g = json.loads(path.read_bytes())[worker]
    full, win = SHAPES[shape]
    stats, page_pairs = replay(g, full, win, True, ps, 0, True)
    assert sorted(i for i, x in page_pairs) == list(range(len(g[1])))
    return dict(
        run=path.stem,
        worker=worker,
        shape=shape,
        stats=stats,
        pages=[x for i, x in sorted(page_pairs)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--ps", type=int, default=4)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--shapes", choices=sorted(SHAPES), nargs="+", default=list(SHAPES))
    args = p.parse_args()
    torch.set_num_threads(1)
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=args.ps)
    )
    tasks = [
        (path, i, shape, args.ps)
        for shape in args.shapes
        for path in args.paths
        for i in range(2)
    ]
    with multiprocessing.get_context("fork").Pool(
        args.workers, maxtasksperchild=1
    ) as pool:
        for item in pool.imap_unordered(run, tasks):
            print(json.dumps(item, separators=(",", ":")), flush=True)
