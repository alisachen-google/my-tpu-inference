"""CPU integration experiment for full-size, non-repeating host restore.
Run against the serving checkout with the local restore patch. Native manager
methods here are array copies and the H2D endpoint is CPU memory."""

import argparse
import datetime
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import RankLockstep
from sglang_tpu.disaggregation.decode_dram_offload.stage_local_restore import (
    StageLocalRestore,
)
from sglang_tpu.disaggregation.decode_dram_offload.stage_pool_builder import (
    stage_pool_layout,
)
from torch import distributed as dist
from torch import multiprocessing as mp

TP = 8
STAGE_LAYERS = 2
LAYERS = TP * STAGE_LAYERS
RUN = 65536
PAGE = 256
WINDOW = 9


def make_layers(rank, steps):
    layers = list(range(LAYERS)) if rank is None else [2 * rank + 1, 2 * rank]
    tp = TP if rank is None else 1
    tensors = [
        torch.empty(
            (steps + WINDOW + 1, 32 // tp, 16, 4, PAGE),
            dtype=torch.float8_e4m3fn,
            device="meta",
        )
        for _ in layers
    ]
    pipe = SimpleNamespace(
        manager=SimpleNamespace(attn_tp_size=tp, pp_size=1),
        producer=rank is not None,
        pools=[{"tag": f"fa.l{4 * i + 3}", "seq_along_lane": True} for i in layers],
        tensors=tensors,
        _total_kv_heads=lambda: 16,
        moves_state=False,
        ring=None,
        stripe=None,
        early_parts=False,
        stage_parts=False,
    )
    host = SimpleNamespace(
        transfer=SimpleNamespace(_device_tensors=[[t] for t in tensors])
    )
    return layers, pipe, host


def stripe(seed, dest, count):
    rng = np.random.default_rng(8000 + seed * TP + dest)
    return rng.integers(0, 256, size=(count, RUN), dtype="u1")


class CPU:
    def __init__(self, rank, pages, chunk):
        self.pages = pages
        self.scratch = np.empty((LAYERS, chunk, RUN), dtype="u1")
        self.device = np.full((LAYERS, pages + WINDOW + 1, RUN), 0xCD, dtype="u1")
        self.src = np.empty((STAGE_LAYERS, pages, TP, RUN), dtype="u1")
        self.frees = 0
        layers, p, h = make_layers(rank, pages)
        for j, layer in enumerate(layers):
            for r in range(TP):
                self.src[j, :, r, :] = stripe(layer, r, pages)
        self.layout = stage_pool_layout(h, stage=rank, stages=TP, pipeline=p)

    def source_read(self, layer, page):
        return self.src[layer, page].tobytes()

    def write_block_bytes(self, layer, page, body):
        self.scratch[layer, page] = np.frombuffer(body, dtype="u1")

    def read_block_bytes(self, layer, page):
        return self.scratch[layer, page].tobytes()

    def load(self, src, dst):
        def finish():
            for a, b in zip(src, dst):
                self.device[:, b] = self.scratch[:, a]

        return SimpleNamespace(synchronize=finish)

    def backup(self, src, dst):
        def finish():
            for a, b in zip(src, dst):
                self.scratch[:, b] = self.device[:, a]

        return SimpleNamespace(synchronize=finish)

    def free(self, i):
        self.frees += 1


def worker(rank, path, steps, repeats, chunks):
    dist.init_process_group(
        "gloo",
        init_method=path,
        rank=rank,
        world_size=TP,
        timeout=datetime.timedelta(seconds=90),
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
    host.transfer.load = hw.load
    host.transfer.backup = hw.backup
    side = list(range(1, WINDOW + 1))
    for chunk in chunks:
        local = StageLocalRestore(
            pools=pools,
            host=host,
            pipeline=pipe,
            lockstep=RankLockstep(dist.group.WORLD),
            page_size=PAGE,
            buffer_pages=chunk,
            min_pages=1,
            verify=False,
        )
        for k in range(repeats + 1):
            # A verification room, then steady trials with independent orders.
            local.verify = k == 0
            rng = np.random.default_rng(52371 + k)
            req = 150 + k
            offer = rng.permutation(steps).tolist()
            given = (1 + rng.permutation(steps + WINDOW)).tolist()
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
                    hw.device[layer, given[:steps]], stripe(layer, rank, steps)[offer]
                ), (layer, rank, k)
            rows = [None] * TP
            dist.all_gather_object(rows, (elapsed, used, admit))
            if rank == 0:
                arr = np.array(rows)
                t = arr[:, 0].max()
                print(
                    "verify" if k == 0 else "steady",
                    chunk,
                    k,
                    round(t, 5),
                    round(steps / t, 1),
                    round(arr[:, 1].sum(), 3),
                    round(arr[:, 2].max() * 1000, 3),
                    flush=True,
                )
        local.worker.shutdown(wait=True)
        dist.destroy_process_group(local.group)
    assert hw.frees == (repeats + 1) * len(chunks)
    dist.destroy_process_group()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--pages", type=int, default=672)
    a.add_argument("--repeats", type=int, default=3)
    a.add_argument("--chunks", type=int, nargs="+", default=[8, 16, 32])
    q = a.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        mp.start_processes(
            worker,
            args=((Path(tmp) / "group").as_uri(), q.pages, q.repeats, q.chunks),
            nprocs=TP,
            start_method="fork",
        )
    print("byte checks passed per trial", q.pages * LAYERS * TP * RUN, flush=True)


if __name__ == "__main__":
    main()
