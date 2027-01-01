"""Alternating host alloc/free timing with the trace disabled or enabled.

The log sink formats each line and counts its size. There is no file I/O.
"""

import csv
import logging
import sys
import time
from unittest.mock import patch

import torch
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang_tpu.disaggregation.decode_dram_offload import dram_offload_hooks as hooks
from sglang_tpu.disaggregation.decode_dram_offload import offload_trace

from pp_blocked_tail import PAGE, alloc_paged_token_slots_extend, build


class Meter(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = self.size = 0

    def emit(self, record):
        line = self.format(record)
        assert "ev=extend_room" in line and "allocated=1" in line
        self.lines += 1
        self.size += len(line) + 1


def run():
    cache, pool = build(128 * PAGE, PAGE)
    meter = Meter()
    logger = offload_trace.logger
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers = [meter]
    tracer = offload_trace.Tracer()
    hooks._trace_prefill_evictions(cache, None, tracer)
    base = StaticKVStorage.take_extend
    hooks._wrap(StaticKVStorage, "take_extend", hooks._trace_extend_room)
    traced = StaticKVStorage.take_extend
    free = pool.available_size()
    for lens in ((256,), (4096,), (128, 409, 256, 3019)):
        rows = len(lens)
        seq = torch.tensor(lens, dtype=torch.int32)
        prefix = torch.zeros_like(seq)
        last = torch.full_like(seq, -1)
        count = 225
        import itertools

        orders = list(itertools.permutations((0, 1, 2)))
        for r in range(-1, 12):
            for active in orders[r % 6]:
                tracer.extend_checks = 0
                with patch.object(
                    StaticKVStorage, "take_extend", traced if active else base
                ):
                    a, b = meter.lines, meter.size
                    idx = tracer.extend_checks
                    start = time.perf_counter_ns()
                    for _ in range(count):
                        if active == 2:
                            tracer.extend_checks = 0
                        out = alloc_paged_token_slots_extend(
                            cache,
                            prefix,
                            prefix,
                            seq,
                            seq,
                            last,
                            sum(lens),
                            return_host=True,
                        )
                        pool.free(out)
                    dt = time.perf_counter_ns() - start
                    assert free == pool.available_size()
                    if active == 2:
                        assert meter.lines - a == count
                    else:
                        assert tracer.extend_checks - idx == active * count
                        assert meter.lines - a == (
                            tracer.extend_checks.bit_length() - idx.bit_length()
                        )
                    if r >= 0:
                        yield dict(
                            tree=sys.argv[1],
                            added=sum(lens),
                            rows=rows,
                            round=r,
                            tracing=active,
                            cycles=count,
                            events=meter.lines - a,
                            elapsed_ns=dt,
                            bytes_total=meter.size - b,
                        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    w = None
    for row in run():
        if w is None:
            w = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
            w.writeheader()
        w.writerow(row)
        sys.stdout.flush()
