"""Compare two or more stage-local restore implementations on identical bytes.
Use the CPU fixture from restore_host29 and unmodified source files via
--variant name=path/to/stage_local_restore.py. Each trial checks every
reordered byte, the untouched destination pages and the released scratch.
A name ending in _half runs with half the configured budget for a transfer width control.
All times are seconds. This does not model a TPU DMA or serving.
"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from restore_host29 import (
    CPU,
    LAYERS,
    PAGE,
    RUN,
    TP,
    WINDOW,
    RankLockstep,
    make_layers,
    stripe,
)

ALGORITHMS = {}


def add_variant(spec):
    label, path = spec.split("=", 1)
    if not label.isidentifier() or label in ALGORITHMS:
        raise ValueError("Expected distinct Python identifiers")
    info = importlib.util.spec_from_file_location("candidate_" + label, Path(path))
    mod = importlib.util.module_from_spec(info)
    sys.modules[info.name] = mod
    info.loader.exec_module(mod)
    ALGORITHMS[label] = mod.StageLocalRestore


def worker(rank, path, steps, chunks, order, repeats, background):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=path,
        world_size=TP,
        rank=rank,
        timeout=datetime.timedelta(seconds=120),
    )
    hw = CPU(rank, steps, max(chunks))
    sender = SimpleNamespace(_mgr=SimpleNamespace(read_block_bytes=hw.source_read))
    pools = SimpleNamespace(
        rank=rank,
        decode_ranks=TP,
        local_full_layout=hw.layout,
        has=lambda i, draft=False: not draft,
        transfer=lambda i: sender,
    )
    _, pipe, host = make_layers(None, steps)
    host.alloc = lambda n: torch.arange(n)
    host.free = hw.free
    host.transfer.num_host_pages = max(chunks)
    host.transfer._mgr = hw
    import concurrent.futures

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    def begin(src, dst):
        job = pool.submit(hw.load(src, dst).synchronize)
        return SimpleNamespace(synchronize=job.result)

    host.transfer.load = begin if background else hw.load
    host.transfer.backup = hw.backup
    side = list(range(1, WINDOW + 1))
    records = []
    capture = lambda kind, **kw: records.append(kw)
    req = 0
    for chunk in chunks:
        algos = {
            name: ALGORITHMS[name](
                pools=pools,
                host=host,
                pipeline=pipe,
                lockstep=RankLockstep(dist.group.WORLD),
                page_size=PAGE,
                buffer_pages=max(1, chunk // 2) if name.endswith("_half") else chunk,
                min_pages=1,
                verify=False,
                tracer=SimpleNamespace(emit=capture),
            )
            for name in order
        }
        for k in range(repeats + 1):
            rng = np.random.default_rng(52371 + k)
            offer = rng.permutation(steps).tolist()
            given = (1 + rng.permutation(steps + WINDOW)).tolist()
            # Rotate every build through every position, then change direction.
            turn = list(order)
            if k:
                i = (k - 1) % len(turn)
                turn = turn[i:] + turn[:i]
                if (k - 1) // len(turn) % 2:
                    turn = list(reversed(turn))
            for name in turn:
                local = algos[name]
                local.verify = k == 0
                req += 1
                hw.device.fill(0xCD)
                dist.barrier()
                start = time.monotonic()
                cpu = time.process_time()
                local.reserve(req, offer)
                n, job = local.activate(req, given, side, 0)
                admit = time.monotonic() - start
                assert (
                    n == steps
                    and job.future.result(timeout=50)
                    and not job.active()
                    and not job.failed()
                )
                elapsed = time.monotonic() - start
                used = time.process_time() - cpu
                assert np.all(hw.device[:, [0, *given[steps:]]] == 0xCD)
                for layer in range(LAYERS):
                    assert np.array_equal(
                        hw.device[layer, given[:steps]],
                        stripe(layer, rank, steps)[offer],
                    ), (layer, rank, k, name)
                rows = [None] * TP
                dist.all_gather_object(rows, (elapsed, used, admit))
                if rank == 0:
                    r = records.pop()
                    assert (
                        not records
                        and r["pages"] == steps
                        and r["verified"] == local.verify
                    )
                    arr = np.array(rows)
                    print(
                        "SAMPLE",
                        ",".join(
                            map(
                                str,
                                [
                                    name,
                                    steps,
                                    chunk,
                                    k,
                                    turn.index(name),
                                    round(arr[:, 0].max(), 7),
                                    round(arr[:, 1].sum(), 7),
                                    round(arr[:, 2].max(), 7),
                                ]
                                + [
                                    round(r[k], 7)
                                    for k in [
                                        "took",
                                        "read_s",
                                        "write_s",
                                        "upload_s",
                                        "check_s",
                                    ]
                                ],
                            )
                        ),
                        flush=True,
                    )
        for alg in algos.values():
            alg.worker.shutdown(wait=True)
            dist.destroy_process_group(alg.group)
            alg.strips = None
    assert hw.frees == (repeats + 1) * len(chunks) * len(order)
    pool.shutdown(wait=True)
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pages", type=int, default=143)
    p.add_argument("--chunks", type=int, nargs="+", default=[16])
    p.add_argument("--variant", action="append", required=True)
    p.add_argument("--background", action="store_true")
    p.add_argument("--repeats", type=int, default=8)
    q = p.parse_args()
    for spec in q.variant:
        add_variant(spec)
    if not (
        len(ALGORITHMS) >= 2 and min(q.chunks) > 0 and q.repeats > 0 and q.pages > 0
    ):
        raise ValueError("Expected two builds and positive dimensions")
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        mp.start_processes(
            worker,
            args=(
                (Path(tmp) / "group").as_uri(),
                q.pages,
                q.chunks,
                tuple(ALGORITHMS),
                q.repeats,
                q.background,
            ),
            nprocs=TP,
            start_method="fork",
        )
    print("validated", q.pages * LAYERS * TP * RUN, flush=True)


if __name__ == "__main__":
    main()
