"""Run inside the PR checkout with the project's TPU CPU test dependencies.

The same resident FULL path is walked by both algorithms. Compare the work for
one extra enqueue lookup, with no server, device transfer or accelerator involved.
"""

from array import array
import gc
from random import Random
from statistics import median
from time import perf_counter_ns

import torch
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang_tpu.testing.decode_dram_offload import full_cache


def sliced(tree, key):
    """Reference on this FULL-only fixture, mirroring the old per-node slices."""
    key, _ = key.maybe_to_bigram_view(tree.is_eagle)
    key = key.page_aligned(tree.page_size)
    node = tree.root_node
    matched = pinned = 0
    while len(key):
        child = node.children.get(key.child_key(tree.page_size))
        if child is None or child.component_data[ComponentType.FULL].value is None:
            break
        prefix = child.key.match(key, page_size=tree.page_size)
        if not prefix:
            break
        node = child
        matched += prefix
        pinned += len(child.key)
        if prefix < len(child.key):
            break
        key = key[prefix:]
    return matched, node.id, pinned


def sliced_touch(tree, key):
    n, node_id, _ = sliced(tree, key)
    if n:
        tree._refresh_full_recency(tree.node_by_id(node_id))
    return n


def measure(depth, ids):
    count = len(ids)
    cache, _ = full_cache(kv_size=count + 256)
    tree = cache.tree_core
    tree.page_size = 256
    values = torch.arange(count, dtype=torch.int64)
    for index in range(1, depth + 1):
        end = count * index // depth
        cache.insert(InsertParams(key=RadixKey(ids[:end]), value=values[:end]))
    hit = RadixKey(ids, limit=count - 1573)
    miss = RadixKey(array("q", [424242]) + ids, limit=len(hit))
    assert tree.touch_full_device_prefix(hit) == 129280
    # Differential cases include divergence inside a page and at a node boundary.
    rng = Random(879 + depth)
    for offset in [
        0,
        1,
        255,
        256,
        count // depth - 1,
        count // depth,
        count - 1,
    ] + rng.sample(range(count), 100):
        other = ids[:]
        if offset == count:
            other.append(100)
        else:
            other[offset] += 1
        for limit in (None, offset, offset + 1, rng.randrange(count)):
            key = RadixKey(other, limit=limit)
            assert sliced(tree, key) == tree.match_full_device_prefix(key)
    gc.collect()
    for key in (hit, miss):
        for name, fn in [
            ("sliced", sliced_touch),
            ("offset", type(tree).touch_full_device_prefix),
        ]:
            samples = []
            for _ in range(155):
                start = perf_counter_ns()
                n = fn(tree, key)
                samples.append((perf_counter_ns() - start) / 1000)
                assert n == (129280 if key is hit else 0)
            print(
                depth,
                name,
                n,
                round(median(samples[5:]), 1),
                round(sorted(samples[5:])[134], 1),
                flush=True,
            )


if __name__ == "__main__":
    token_ids = array("q", Random(1865).choices(range(120000), k=131072))
    print("depth method matched median_us p90_us", flush=True)
    for depth in (1, 16, 64):
        measure(depth, token_ids)
