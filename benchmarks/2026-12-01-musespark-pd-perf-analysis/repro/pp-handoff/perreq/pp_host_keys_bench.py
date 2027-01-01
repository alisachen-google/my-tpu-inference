"""Paired timings of leaf-key and recall metadata preparation.

Use an isolated trusted checkout of the candidate on PYTHONPATH. Requests
are synthetic int64 arrays created from private length-only inputs.
The matching, cache insert, optional byte checks and all transfers are
outside timing. No storage backend and no external linker.
"""

import argparse
import ast
import csv
import gc
import json
import random
import sys
import time
from array import array
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang_tpu.disaggregation.decode_dram_offload import radix_host_ops as ops


def parent_methods(parent):
    path = parent / "sglang_tpu/disaggregation/decode_dram_offload/radix_host_ops.py"
    src = path.read_text()
    assert "_page_hashes(core, list(key.token_ids[: len(key)]), page_size)" in src
    body = [
        v
        for v in ast.parse(src).body
        if isinstance(v, ast.FunctionDef)
        and v.name in ("prefix_radix_key", "_page_hashes")
    ]
    assert len(body) == 2
    namespace = dict(vars(ops))
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["prefix_radix_key"], namespace["_page_hashes"]


def compare(shape, which, methods, seed):
    old_prefix, old_hashes = methods
    page = 256
    req = SimpleNamespace(extra_key="model", cache_salt="tenant")
    ctx = SimpleNamespace(enable_storage=False, enable_external_cache_linker=False)

    def baseline(n):
        if which == "prompt":
            return RadixKey(
                array("q", req.origin_input_ids),
                extra_key=req.extra_key,
                cache_salt=req.cache_salt,
            ).page_aligned(page), None
        k = old_prefix(req=req, num_tokens=n)
        return k, old_hashes(ctx, list(k.token_ids[: len(k)]), page)

    def change(n):
        if which == "prompt":
            return ops.aligned_prompt_key(req, page), None
        k = ops.prefix_radix_key(req=req, num_tokens=n)
        return k, ops._page_hashes(ctx, k, page)

    functions = [baseline, change]
    randomizer = random.Random(seed)
    order = list(shape)
    randomizer.shuffle(order)
    arms = [0, 1] * ((len(order) + 1) // 2)
    randomizer.shuffle(arms)
    source = array("q", range(4096, 4096 + max(order) + page))
    pairs = []
    for i, n in enumerate(order[:8] + order):
        assert n > 0
        if which == "recall":
            assert n % page == 0
        req.origin_input_ids = source[: n + (page if which == "recall" else 0)]
        results = [None, None]
        dt = [None, None]
        for j in (arms[i % len(order)], 1 - arms[i % len(order)]):
            t = time.perf_counter_ns()
            results[j] = functions[j](n)
            dt[j] = (time.perf_counter_ns() - t) / 1000
        (a, h), (b, k) = results
        assert (
            a.token_ids == b.token_ids
            and h == k
            and a.cache_salt == b.cache_salt
            and a.extra_key == b.extra_key
        )
        assert len(b) == n // page * page
        assert b.token_ids is not req.origin_input_ids
        del results, a, b, h, k
        if i >= 8:
            pairs.append(dt)
    assert len(pairs) == len(shape)
    z = np.asarray(pairs)
    return dict(
        calls=len(order),
        tokens=sum(order),
        before_s=z[:, 0].sum() / 1e6,
        after_s=z[:, 1].sum() / 1e6,
        paired_us=np.median(z[:, 1] - z[:, 0]),
        faster=(z[:, 1] < z[:, 0]).sum(),
        before_us=np.median(z[:, 0]),
        after_us=np.median(z[:, 1]),
        before95_us=np.percentile(z[:, 0], 95),
        after95_us=np.percentile(z[:, 1], 95),
    )


def main(a):
    methods = parent_methods(a.parent)
    out = None
    gc.collect()
    was = gc.isenabled()
    try:
        gc.disable()
        for path in a.files:
            data = json.loads(path.read_text())
            for k in ("recall", "prompt"):
                d = compare(data[k], k, methods, a.seed)
                row = dict(
                    run=path.name.split(".")[0],
                    key=k,
                    seed=a.seed,
                    **{
                        k: round(v, 6) if isinstance(v, float) else v
                        for k, v in d.items()
                    },
                )
                if out is None:
                    out = csv.DictWriter(
                        sys.stdout, fieldnames=list(row), lineterminator="\n"
                    )
                    out.writeheader()
                out.writerow(row)
                sys.stdout.flush()
    finally:
        if was:
            gc.enable()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parent", type=Path)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--seed", type=int, default=998)
    main(p.parse_args())
