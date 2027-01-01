"""Measure a synchronous lookup on real CPU Full+SWA tree code with synthetic ids."""

import csv
import gc
import os
import random
import statistics
import sys
import time
import tracemalloc
from array import array
from types import SimpleNamespace

import torch
import pp_dual_replay as model
from pp_blocked_tail import SWA, h
from sglang.srt.mem_cache.common import _req_radix_key, touch_waiting_prefix
from sglang.srt.mem_cache.radix_cache import RadixKey


def parent(req, cache):
    cache.touch_prefix(
        _req_radix_key(cache, req, req.origin_input_ids + req.output_ids)
    )


def run(n, share):
    model.WIDTH = 256
    model.WINDOW = 2048
    cache, a = model.build(n + 512, n + 512)
    assert cache.page_size == 256 and cache.tree_core.page_size == 256
    ids = array("q", range(300, 300 + n))
    q = ids + array("q", range(127))
    out = a.full_attn_allocator.alloc(n)
    win = a.swa_attn_allocator.alloc(n)
    a.set_full_to_swa_mapping(out, win)
    cache.insert(
        h.InsertParams(
            key=RadixKey(ids),
            value=out,
            prev_prefix_len=0,
            component_evicted_seqlens={SWA: 0},
        )
    )
    if share < n:
        q[share] = -3
    req = SimpleNamespace(
        origin_input_ids=q, output_ids=array("q"), extra_key=None, cache_salt=None
    )
    assert (
        cache.match_prefix(h.MatchPrefixParams(key=RadixKey(q))).device_prefix_len
        == share
    )
    impl = RadixKey.page_aligned_view
    compare = RadixKey.match_at
    try:
        variants = [
            ("parent", parent, RadixKey.page_aligned),
            ("borrow-input", touch_waiting_prefix, RadixKey.page_aligned),
            ("view-only", parent, impl),
            ("both", touch_waiting_prefix, impl),
        ]
        for method in ("original", "vector"):
            if method == "vector":
                from longkey import compare_long_keys

                def vector(key, other, offset, page_size=1):
                    return compare_long_keys(compare, key, other, offset, page_size)

                RadixKey.match_at = vector
            samples = {label: [] for label, _, _ in variants}
            peaks = {}
            rng = random.Random(4802 + n + share)
            count = (10 if share and method == "original" else 40) if n >= 65536 else 70
            for label, fn, align in variants:
                RadixKey.page_aligned_view = align
                for _ in range(3):
                    fn(req, cache)
                tracemalloc.start()
                fn(req, cache)
                peaks[label] = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
            for _ in range(13):
                rng.shuffle(variants)
                for label, fn, align in variants:
                    RadixKey.page_aligned_view = align
                    fn(req, cache)
                    begin = time.thread_time_ns()
                    for _ in range(count):
                        fn(req, cache)
                    samples[label].append(
                        (time.thread_time_ns() - begin) / count / 1000
                    )
            for label, values in samples.items():
                yield dict(
                    tokens=len(q),
                    share=share,
                    match=method,
                    arm=label,
                    samples=len(values),
                    loops=count,
                    median_us=round(statistics.median(values), 3),
                    p25_us=round(sorted(values)[3], 3),
                    p75_us=round(sorted(values)[9], 3),
                    peak=peaks[label],
                )
            assert (
                cache.match_prefix(
                    h.MatchPrefixParams(key=RadixKey(q))
                ).device_prefix_len
                == share
            )
            assert bytes(ids) == bytes(array("q", range(300, 300 + n)))
    finally:
        RadixKey.match_at = compare
        RadixKey.page_aligned_view = impl


def main():
    cpu = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu[-1 - int(sys.argv[1])]})
    torch.set_num_threads(1)
    h.copy_ahead_module.install(cache_cls=h.UnifiedRadixCache)
    writer = None
    for n in (8192, 131072, 262144):
        for shared in (0, n):
            gc.collect()
            gc.disable()
            for row in run(n, shared):
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                sys.stdout.flush()
            gc.enable()


if __name__ == "__main__":
    main()
