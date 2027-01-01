"""Measure host overhead on an already-complete event. No device transfer."""

import gc
import statistics as st
import time

from sglang_tpu import cache_wait_diag as d
from sglang_tpu.tpu_dma_hybrid_cache_controller import (
    BatchGateCounter,
    _TimedBatchGateCounter,
)


class Ready:
    def synchronize(self):
        pass


def time_counter(cls, n, repeat):
    c = cls()
    for i in range(c.num_counters):
        c.set_event(i, Ready())
    c.set_consumer(0)
    fn = c.update_producer if repeat else c.wait
    start = time.perf_counter_ns()
    for _ in range(n):
        fn()
    return (time.perf_counter_ns() - start) / n


if __name__ == "__main__":
    n = 20000
    r = 11
    gc.collect()
    gc.disable()
    for mode in [0, 1]:
        rows = []
        for step in range(r + 2):
            classes = (BatchGateCounter, _TimedBatchGateCounter)
            if step % 2:
                classes = classes[::-1]
            costs = {c: time_counter(c, n, mode) for c in classes}
            if step >= 2:
                a, b = costs[BatchGateCounter], costs[_TimedBatchGateCounter]
                rows.append((a, b, b - a))
        print(
            "reuse" if mode else "gate", *[round(st.median(z), 2) for z in zip(*rows)]
        )
    g = d._STATS._take_gates()
    assert all(g[x][0] == n * (r + 2) for x in ("h2d_reuse", "h2d_gate"))
