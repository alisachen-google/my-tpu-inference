"""Cold, reused and duplicate FULL slots in a CPU FULL+SWA request lifecycle.

Run from the checkout containing both changes. Supply trusted base,
key-only and slot-only checkouts. Keep the same allocator and the same
physical locations in all four arms. Time only checkpoint and release.
"""

import argparse
import gc
import json
import random
import time
from array import array
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from checkpoint_bench91 import CACHE, QUAL, alternate, row
from lineage84 import PAGE, WINDOW, cp, fixture, pd, probe
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.mem_cache.common import checkpoint_kv_cache


def floor(n):
    return n // PAGE * PAGE


def tail_start(length):
    return floor(max(length - WINDOW, 0))


def prime(prompt, slots, situation, *, prepare=None):
    """Seed an empty cache or the prefix consumed on the same D."""
    if situation == "cold":
        req, tree, q = row(prompt, slots)
        req.kv.set_evicted_seqlen("swa", tail_start(len(prompt)))
        return req, tree, q, slots, 0
    count = (
        situation
        if isinstance(situation, int)
        else floor(len(prompt) - (8192 if situation == "reuse" else 256))
    )
    assert 0 < count < len(prompt) and count % PAGE == 0
    previous = slots[:count] + len(slots) + (-len(slots)) % PAGE + PAGE
    prior, tree, q = row(prompt[:count], previous)
    prior.kv.set_evicted_seqlen("swa", tail_start(count))
    prior.finished_reason = "stop"
    prior.finished_len = 1
    cp.release_kv_cache(prior, tree, checkpoint=True)
    assert tree.evictable_size() == count
    if prepare is not None:
        prepare(tree, prompt, count)
    req, held = probe(q, prompt)
    expected = min(count, tail_start(len(prompt)))
    assert len(held) == expected, (len(held), expected, count)
    assert torch.equal(held, previous[:expected])
    assert req.prefix_len == expected
    cp.dram_offload_hooks._decode_add(MagicMock(), q, req)
    pool = tree.req_to_token_pool
    pool.req_to_token = slots.clone()[None, :]
    pool.req_to_token[0, :expected] = held
    pool.write.side_effect = pool.req_to_token.__setitem__
    pool.write.reset_mock()
    canonical = slots.clone()
    canonical[:count] = previous
    req.kv = ReqKvInfo(
        req_pool_idx=0,
        kv_committed_len=len(prompt),
        kv_allocated_len=len(prompt),
        cache_protected_len=0,
    )
    req.kv.set_evicted_seqlen("swa", tail_start(len(prompt)))
    # DecodePreallocQueue protects the matched length after preallocation.
    req.kv.protect_prefix(len(held))
    req.output_ids = array("q", [1001])
    req.refresh_fill_ids()
    req.extend_end = len(prompt)
    return req, tree, q, canonical, expected


def step(fn, prompt, answer, slots, kind, *, prepare=None):
    setattr(CACHE, QUAL, fn)
    req, tree, q, canonical, held = prime(prompt, slots, kind, prepare=prepare)
    pool = tree.req_to_token_pool
    n = len(prompt)
    committed = n + len(answer) - 1
    req.swa_branching_seqlen = None
    t0 = time.perf_counter_ns()
    checkpoint_kv_cache(req, tree)
    t1 = time.perf_counter_ns()
    at_entry = pool.write.call_count
    assert req.kv.cache_protected_len == floor(n)
    req.sampling_params.max_new_tokens = max(8192, len(answer))
    req.output_ids.extend(answer[1:])
    req.kv.kv_committed_len = committed
    req.kv.kv_allocated_len = committed
    req.kv.set_evicted_seqlen("swa", tail_start(committed))
    req.finished_reason = "stop"
    req.finished_len = len(answer)
    t2 = time.perf_counter_ns()
    cp.release_kv_cache(req, tree, checkpoint=True)
    t3 = time.perf_counter_ns()
    calls = pool.write.call_count
    assert tree.evictable_size() == floor(committed)
    assert cp.host_is_untouched(tree)
    # The part of the overlapping SWA window on an existing live path
    # must use the old FULL locations, even with fresh incoming values.
    torch.testing.assert_close(pool.req_to_token[0], canonical)
    req.full_untruncated_fill_ids[0] = -3
    req.origin_input_ids[0] = -5
    nxt, kept = probe(q, prompt + answer + array("q", range(40001, 42049)))
    assert len(kept) == floor(committed)
    assert torch.equal(kept, canonical[: len(kept)])
    with cp.hooked_eviction():
        tree.evict(cp.EvictParams(num_tokens=committed + PAGE))
        assert len(tree.path_device_indices(nxt.last_node)) == len(kept)
        tree.unlock(nxt.lock)
        tree.evict(cp.EvictParams(num_tokens=committed + PAGE))
    assert not cp.tree_nodes(tree) and cp.host_is_untouched(tree)
    return np.array([t1 - t0, t3 - t2]) / 1e6, [held, at_entry, calls - at_entry]


def measure(args):
    original = getattr(CACHE, QUAL)
    arms = [alternate(a) for a in [args.base, args.key, args.slots]] + [original]
    torch.set_num_threads(1)
    rng = random.Random(args.seed)
    results = {}
    try:
        for n in args.length:
            prompt = array("q", range(4000, 4000 + n))
            answer = array("q", range(1001, 1001 + args.generated))
            length = n + len(answer) - 1
            pages = (length + PAGE - 1) // PAGE
            order = list(range(1, pages + 1))
            rng.shuffle(order)
            slots = (
                (torch.tensor(order)[:, None] * PAGE + torch.arange(PAGE)).flatten()[
                    :length
                ]
            ).to(torch.int32)
            for kind in args.mode:
                gc.collect()
                gc.disable()
                values = []
                counts = None
                order = list(range(4))
                for i in range(args.repeats + args.warmup):
                    if i % 4 == 0:
                        rng.shuffle(order)
                    batch = np.zeros((4, 2))
                    marks = [None] * 4
                    for arm in order:
                        batch[arm], marks[arm] = step(
                            arms[arm], prompt, answer, slots, kind
                        )
                    order = order[1:] + order[:1]
                    if counts is None:
                        counts = marks
                    assert marks == counts
                    if i >= args.warmup:
                        values.append(batch)
                    if i % 4 == 3:
                        gc.collect(0)
                gc.enable()
                raw = np.asarray(values)
                total = raw.sum(2)
                diff = total[:, 0, None] - total[:, 1:]
                bs = np.random.default_rng(args.seed + n).integers(
                    len(diff), size=(5000, len(diff))
                )
                ci = np.percentile(np.median(diff[bs], axis=1), [2.5, 97.5], axis=0)
                obj = dict(
                    n=n,
                    mode=kind,
                    count=len(values),
                    receipts=counts,
                    median=np.median(total, axis=0).round(4).tolist(),
                    by_stage=np.median(raw, axis=0).round(4).tolist(),
                    delta=np.median(diff, axis=0).round(4).tolist(),
                    ci=ci.round(4).tolist(),
                )
                print(json.dumps(obj), flush=True)
                results[f"{n}_{kind}"] = raw.tolist()
    finally:
        setattr(CACHE, QUAL, original)
        gc.enable()
    if args.details:
        print(json.dumps(results), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "key", "slots"):
        p.add_argument(k, type=Path)
    p.add_argument("--length", type=int, nargs="+", default=[32769, 131073, 262145])
    p.add_argument(
        "--mode",
        nargs="+",
        choices=["cold", "reuse", "overlap"],
        default=["cold", "reuse", "overlap"],
    )
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--repeats", type=int, default=40)
    p.add_argument("--generated", type=int, default=1025)
    p.add_argument("--seed", type=int, default=92)
    p.add_argument("--details", action="store_true")
    a = p.parse_args()
    assert a.warmup >= 0 and a.repeats >= 4 and a.warmup % 4 == a.repeats % 4 == 0
    assert a.generated > 0 and min(a.length) > 8192 + PAGE
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=PAGE)
    )
    original = pd.SWAComponent.create_match_validator

    def validate(comp, *args, **kwargs):
        return pd._create_swa_match_validator(original, comp, *args, **kwargs)

    checkpoint = CACHE.checkpoint

    def check(cache, req, **kwargs):
        return cp.dram_offload_hooks._checkpoint(checkpoint, cache, req, **kwargs)

    with (
        patch.object(pd.SWAComponent, "create_match_validator", validate),
        patch.object(CACHE, "checkpoint", check),
    ):
        measure(a)
