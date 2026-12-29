"""Eight-process CPU pilot for PP-stage to TP-rank host redistribution.
Synthetic tensors only. No TPU memory or real inference workloads here.
"""

import argparse
import datetime
import mmap
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch import multiprocessing as mp

RANKS = 8
LAYERS = 2
RUN = 65536
MIB = 1 << 20


# Each process owns two layers, and the D rank needs one head run from every layer.
def reference():
    from sglang_tpu.disaggregation.raiden.pool_spans import (
        _head_major_run_spans,
        head_runs,
        seq_along_lane_head_run_bytes,
    )

    ten = torch.empty((1, 32, 16, 4, 256), dtype=torch.float8_e4m3fn, device="meta")
    size = seq_along_lane_head_run_bytes(ten)
    spans = _head_major_run_spans(
        head_run=size,
        num_pages=3,
        runs=head_runs(1, 0, 8, 16),
        dst_tp=8,
        total_kv_heads=16,
    )
    assert len(spans) == 3 * RANKS
    for s in spans:
        assert (
            s.dst_offset_bytes == s.src_block_ordinal * RUN
            and s.size_bytes == RUN
            and s.count == 1
        )
        assert s.src_offset_bytes == s.dst_unit_ordinal * RUN
    print(
        "reference runs",
        len(spans),
        "bytes per rank per layer",
        RUN,
        "rank total",
        RANKS * LAYERS * RUN,
        flush=True,
    )


def owner(rank, slots):
    # A different stream per layer, page and destination, bytes checked outside timing.
    gen = np.random.default_rng(seed=128531 + rank)
    return gen.integers(0, 256, (LAYERS, slots, RANKS, RUN), dtype=np.uint8)


def worker(rank, rdzv, arena, chunk, steps, repeats):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + rdzv,
        world_size=RANKS,
        rank=rank,
        timeout=datetime.timedelta(seconds=120),
    )
    slots = max(32, chunk * 3)
    src = owner(rank, slots)
    perm = np.random.default_rng(7473).permutation(slots)
    target = np.zeros((RANKS, LAYERS, chunk, RUN), dtype="u1")
    mat = np.ndarray((RANKS, RANKS, LAYERS, chunk, RUN), dtype="u1", buffer=arena)
    tx, rx = np.zeros_like(target), np.zeros_like(target)
    send, recv = torch.from_numpy(tx), torch.from_numpy(rx)

    def exchange(seq, mode):
        off = seq * chunk % slots
        idx = perm[np.arange(off, off + chunk) % slots]
        out = tx if mode == "gloo" else mat[rank]
        for layer in range(LAYERS):
            for j, page in enumerate(idx):
                out[:, layer, j, :] = src[layer, page]
        if mode == "gloo":
            dist.all_to_all_single(recv, send)
            target[:] = rx
        else:
            dist.barrier()
            target[:] = mat[:, rank]
            # No producer may reuse its send slots until all consumers have finished.
            dist.barrier()
        return idx

    for mode in ("shm", "gloo"):
        idx = exchange(0, mode)
        for stage in range(RANKS):
            # Recreate the independent sender bytes to verify all destination pages.
            expected = owner(stage, slots)[:, :, rank, :][:, idx].copy()
            assert np.array_equal(target[stage], expected), (rank, mode, stage)
        dist.barrier()
        for i in range(3):
            exchange(i, mode)
        for trial in range(repeats):
            dist.barrier()
            times = []
            cpu0 = time.process_time()
            t = time.perf_counter()
            start = t
            for i in range(steps):
                exchange(i, mode)
                now = time.perf_counter()
                times.append(now - t)
                t = now
            elapsed = t - start
            cpu = time.process_time() - cpu0
            obs = torch.tensor([elapsed, cpu, *times], dtype=torch.float64)
            all_obs = [torch.empty_like(obs) for _ in range(RANKS)]
            dist.all_gather(all_obs, obs)
            if rank == 0:
                a = np.stack([v.numpy() for v in all_obs])
                elapsed = a[:, 0].max()
                busy = a[:, 1].sum()
                print(
                    mode,
                    chunk,
                    steps,
                    trial,
                    "sec",
                    round(elapsed, 4),
                    "pages/s",
                    round(steps * chunk / elapsed, 1),
                    "cpu_s",
                    round(busy, 3),
                    "slowest rank chunk ms",
                    np.round(
                        np.quantile(a[:, 2:].max(0) * 1000, [0.5, 0.9, 0.99]), 3
                    ).tolist(),
                    flush=True,
                )
        dist.barrier()
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=int, default=672)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--chunks", type=int, nargs="+", default=[8, 16, 32])
    args = parser.parse_args()
    torch.set_num_threads(1)
    reference()
    for chunk in args.chunks:
        assert chunk > 0 and args.pages % chunk == 0
        with (
            tempfile.TemporaryDirectory() as tmp,
            mmap.mmap(-1, RANKS * chunk * MIB) as arena,
        ):
            f = str(Path(tmp) / "group")
            mp.start_processes(
                worker,
                args=(f, arena, chunk, args.pages // chunk, args.repeats),
                nprocs=RANKS,
                start_method="fork",
            )
        print(
            "passed",
            args.repeats,
            "trials, verified",
            RANKS * chunk * MIB,
            "bytes per mode",
            flush=True,
        )


if __name__ == "__main__":
    main()
