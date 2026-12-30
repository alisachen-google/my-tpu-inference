"""Host cost of constructing a FULL device eviction heap. No TPU or live tokens."""

from array import array
from functools import partial
from statistics import median
import gc
from time import perf_counter_ns
from types import SimpleNamespace
import weakref

from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang_tpu.disaggregation.decode_dram_offload import dram_offload_hooks
from sglang_tpu.testing.decode_dram_offload import full_cache


def measure(leaves, wait, depth):
    cache, allocator = full_cache(
        kv_size=leaves * depth * (depth + 1) * 2 + 8, host_capacity=64
    )
    core = cache.tree_core
    driver = core.components_by_type[ComponentType.FULL]
    pending = IndexedReqList(ListKind.PD_PREALLOC, req_of=lambda e: e.req)
    for i in range(leaves):
        path = []
        for j in range(1, depth + 1):
            v = array("q", [100 + i] * (j * 4))
            cache.insert(InsertParams(key=RadixKey(v), value=allocator.alloc(len(v))))
            path.append(core.match_full_device_prefix(RadixKey(v))[1])
        if i < wait:
            move(
                [
                    SimpleNamespace(
                        req=SimpleNamespace(owner_list=None),
                        _pd_waiting_full_ids=tuple(path),
                    )
                ],
                pending,
            )
    assert len(core.evictable_device_leaves) == leaves
    callback = getattr(dram_offload_hooks, "_queued_full_ids", None)
    for enabled in [False, True] if callback else [False]:
        if callback:
            driver.device_eviction_hints = (
                partial(callback, weakref.ref(pending), weakref.ref(cache))
                if enabled
                else None
            )

        def one():
            driver.evict_device_start(4)
            driver.evict_device_end()

        driver.evict_device_start(4)
        assert len(driver._evict_device_heap) == leaves
        if enabled:
            assert len(driver.device_eviction_hints()) == wait * depth
            assert sum(key[0] for key, _ in driver._evict_device_heap) == wait
        driver.evict_device_end()
        gc.disable()
        try:
            times = []
            for j in range(23):
                start = perf_counter_ns()
                for _ in range(200):
                    one()
                if j >= 2:
                    times.append((perf_counter_ns() - start) / 200_000)
            print(
                leaves,
                wait,
                depth,
                enabled,
                round(median(times), 2),
                round(sorted(times)[18], 2),
                flush=True,
            )
        finally:
            gc.enable()


if __name__ == "__main__":
    print("leaves queued depth hint median_us p90_us", flush=True)
    for n, k, d in [(32, 4, 2), (128, 16, 4), (256, 32, 8)]:
        measure(n, k, d)
