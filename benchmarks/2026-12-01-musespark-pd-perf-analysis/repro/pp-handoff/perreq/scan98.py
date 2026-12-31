"""Compare FULL + SWA splits using the same D replica and sequence order."""

import argparse
import contextlib
import io
import json
import multiprocessing
import time
from pathlib import Path

import torch

from dual98 import fixture, one

POOLS = {
    16: (6614784, 411648),
    32: (7261184, 225280),
    48: (7507968, 155648),
    64: (7637760, 118784),
    80: (7717888, 96256),
    96: (7772160, 79872),
}


def run(arg):
    path, ps, r, group, limit = arg
    full, win = POOLS[r]
    begin = time.monotonic()
    with contextlib.redirect_stdout(io.StringIO()):
        a, aa = one(path, group, full, win, True, ps, limit, True)
        b, bb = one(path, group, full, win, False, ps, limit, True)
    assert all(i == j for (i, _), (j, _) in zip(aa, bb, strict=True))
    less = [v - u for (_, v), (_, u) in zip(aa, bb) if v > u]
    more = [u - v for (_, v), (_, u) in zip(aa, bb) if v < u]
    return dict(
        run=Path(path).stem,
        group=group,
        ps=ps,
        ratio=r,
        limit=limit,
        elapsed=round(time.monotonic() - begin, 2),
        a=a,
        b=b,
        benefit=[len(less), sum(less)],
        cost=[len(more), sum(more)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--ps", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--ratios", nargs="+", type=int, default=[16, 64, 32, 48])
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(1)
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=args.ps)
    )
    tasks = [
        (path, args.ps, r, g, args.limit)
        for r in args.ratios
        for path in args.paths
        for g in range(2)
    ]
    with multiprocessing.get_context("fork").Pool(
        args.workers, maxtasksperchild=1
    ) as pool:
        for row in pool.imap_unordered(run, tasks):
            print(json.dumps(row, separators=(",", ":")), flush=True)
