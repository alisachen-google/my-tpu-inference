"""Measure prebuilt and final FULL+SWA checkpoints on deterministic CPU rows.

Run in the checkout under test. Pass a trusted comparison checkout. The
two trees must differ in _checkpoint_into_tree only, except for tests.
Use the registered TPU CPU test dependencies and lineage84 on sys.path.
Times exclude setup, request construction and output generation. This is
single-process scheduler work, including test doubles, not device timing.
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import random
import time
from array import array
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from lineage84 import PAGE, cp, fixture, make_cache, pd, probe
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.mem_cache.common import checkpoint_kv_cache

CACHE = cp.UnifiedRadixCache
QUAL = "_checkpoint_into_tree"
REL = Path("python/sglang/srt/mem_cache/unified_radix_cache.py")


def split(source):
    mod = ast.parse(source)
    (cls,) = [
        n for n in mod.body if isinstance(n, ast.ClassDef) and n.name == CACHE.__name__
    ]
    (fn,) = [n for n in cls.body if getattr(n, "name", None) == QUAL]
    cls.body.remove(fn)
    return ast.dump(mod), fn


def alternate(tree):
    original, _ = split(REL.read_text())
    alt, func = split((tree / REL).read_text())
    if original != alt:
        raise ValueError("Other code in the controller differs")
    code = compile(ast.Module(body=[func], type_ignores=[]), str(tree / REL), "exec")
    namespace = dict(getattr(CACHE, QUAL).__globals__)
    exec(code, namespace)
    return namespace[QUAL]


def row(prompt, slots):
    tree, queue = make_cache()
    pool = tree.req_to_token_pool
    pool.req_to_token = slots.clone()[None, :]
    pool.write.side_effect = pool.req_to_token.__setitem__
    req, indices = probe(queue, prompt)
    assert not len(indices)
    cp.dram_offload_hooks._decode_add(MagicMock(), queue, req)
    assert not req.skip_radix_cache_insert
    n = len(prompt)
    req.kv = ReqKvInfo(
        req_pool_idx=0, kv_committed_len=n, kv_allocated_len=n, cache_protected_len=0
    )
    req.output_ids = array("q", [1001])
    req.refresh_fill_ids()
    req.extend_end = n
    return req, tree, queue


def run(fn, prompt, slots, answer, check=True):
    setattr(CACHE, QUAL, fn)
    req, tree, queue = row(prompt, slots)
    t0 = time.perf_counter_ns()
    checkpoint_kv_cache(req, tree)
    t1 = time.perf_counter_ns()
    assert req.kv.cache_protected_len == len(prompt) // PAGE * PAGE
    req.output_ids.extend(answer[1:])
    n = len(prompt) + len(answer) - 1
    req.kv.kv_committed_len = n
    req.kv.kv_allocated_len = n
    req.finished_reason = "stop"
    req.finished_len = len(answer)
    t2 = time.perf_counter_ns()
    cp.release_kv_cache(req, tree, checkpoint=True)
    t3 = time.perf_counter_ns()
    assert cp.host_is_untouched(tree)
    assert tree.evictable_size() == n // PAGE * PAGE
    if check:
        req.full_untruncated_fill_ids[0] = -1
        req.origin_input_ids[0] = -2
        _, kept = probe(queue, prompt + answer + array("q", range(77777, 79825)))
        assert len(kept) == n // PAGE * PAGE
        assert torch.equal(kept, slots[: len(kept)].long())
    return np.array([t1 - t0, t3 - t2]) / 1e6


def bench(args):
    old = getattr(CACHE, QUAL)
    functions = [alternate(args.base), old]
    rng = random.Random(args.seed)
    torch.set_num_threads(1)
    results = {}
    try:
        for n in args.length:
            length = n + args.generated - 1
            assert n > 0 and args.generated > 0
            pages = (length + PAGE - 1) // PAGE
            prompt = array("q", range(4000, 4000 + n))
            answer = array("q", range(1001, 1001 + args.generated))
            order = list(range(1, pages + 1))
            rng.shuffle(order)
            slots = (
                (torch.tensor(order)[:, None] * PAGE + torch.arange(PAGE)).flatten()[
                    :length
                ]
            ).to(torch.int32)
            gc.collect()
            gc.disable()
            pairs = []
            firsts = [0, 1] * ((args.repeats + args.warmup) // 2)
            rng.shuffle(firsts)
            for i, first in enumerate(firsts):
                sample = [None, None]
                for arm in [first, 1 - first]:
                    sample[arm] = run(functions[arm], prompt, slots, answer)
                if i >= args.warmup:
                    pairs.append(sample)
                if (i + 1) % 2 == 0:
                    gc.collect()
            gc.enable()
            times = np.asarray(pairs)
            totals = times.sum(2)
            diff = totals[:, 0] - totals[:, 1]
            boot = np.random.default_rng(args.seed + n).integers(
                len(diff), size=(5000, len(diff))
            )
            print(
                n,
                len(diff),
                "median",
                np.median(times, axis=0).round(3).tolist(),
                "pair",
                np.median(totals, 0).round(3).tolist(),
                "paired saving",
                np.median(diff).round(3).item(),
                "CI",
                np.percentile(np.median(diff[boot], axis=1), [2.5, 97.5])
                .round(3)
                .tolist(),
                flush=True,
            )
            results[n] = times.tolist()
    finally:
        gc.enable()
        setattr(CACHE, QUAL, old)
    if args.details:
        print(json.dumps(results), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument(
        "--length", nargs="+", type=int, default=[8193, 131072, 131073, 262144, 524289]
    )
    p.add_argument("--generated", type=int, default=1025)
    p.add_argument("--repeats", type=int, default=40)
    p.add_argument("--warmup", type=int, default=6)
    p.add_argument("--seed", type=int, default=91)
    p.add_argument("--details", action="store_true")
    args = p.parse_args()
    if args.repeats < 2 or args.warmup < 0 or args.repeats % 2 or args.warmup % 2:
        raise ValueError("Use a positive even sample count and even warmup count")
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
        bench(args)
