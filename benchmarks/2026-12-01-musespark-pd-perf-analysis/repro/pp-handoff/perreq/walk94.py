"""Paired timings for total FULL + SWA checkpoint work versus prefix depth.

Run from the candidate checkout, using a trusted control checkout as
the only positional parameter. Tie the existing request fixture to
a synthetic chain before the first hold. Measure the two checkpoint
sites only. Check physical indices, hit, lock and eviction after each pair.
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import random
import sys
from array import array
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from rebind92 import CACHE, QUAL, PAGE, fixture, cp, pd, step
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore

SOURCE = Path("python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py")
FUNCS = (
    "_rotation_conflict",
    "_insert_walk_step",
    "_finish_insert_walk_node",
    "_insert_commit_step",
)


def source(root):
    parsed = ast.parse((root / SOURCE).read_text())
    (cls,) = [
        c
        for c in parsed.body
        if isinstance(c, ast.ClassDef) and c.name == UnifiedTreeCore.__name__
    ]
    impl = []
    for name in FUNCS:
        (fn,) = [c for c in cls.body if getattr(c, "name", None) == name]
        cls.body.remove(fn)
        impl.append(fn)
    return ast.dump(parsed), impl


def get_versions(base):
    original = {k: getattr(UnifiedTreeCore, k) for k in FUNCS}
    test, _ = source(Path.cwd())
    ref, impl = source(base)
    assert ref == test, "unexpected changes"
    namespace = dict(original[FUNCS[0]].__globals__)
    code = compile(ast.Module(body=impl, type_ignores=[]), str(base / SOURCE), "exec")
    exec(code, namespace)
    return {k: namespace[k] for k in FUNCS}, original


def install(functions):
    for k, fn in functions.items():
        setattr(UnifiedTreeCore, k, fn)


@contextmanager
def count_copies():
    get = RadixKey.__getitem__
    sizes = []

    def traced(key, idx):
        result = get(key, idx)
        if (
            isinstance(idx, slice)
            and idx.start
            and idx.stop is None
            and sys._getframe(1).f_code.co_name in FUNCS
        ):
            sizes.append(len(result))
        return result

    with patch.object(RadixKey, "__getitem__", traced):
        yield sizes


def prepare(tree, prompt, n, cuts):
    for cut in sorted(cuts, reverse=True):
        assert 0 < cut < n and cut % PAGE == 0
        tree.match_prefix(MatchPrefixParams(key=RadixKey(prompt, limit=cut)))
    # A live sliding window can already have split a FULL node.
    node = tree.tree_core.root_node
    boundaries = []
    seen = 0
    while node.children:
        (node,) = node.children.values()
        seen += len(node.key)
        boundaries.append(seen)
    assert set(cuts).issubset(boundaries)
    assert seen == n
    return boundaries


def walk(n, out, held, cuts, repeats, warmup, rng, arms):
    prompt = array("q", range(4000, 4000 + n))
    answer = array("q", range(1001, 1001 + out))
    length = n + out - 1
    pages = (length + PAGE - 1) // PAGE
    order = list(range(1, pages + 1))
    rng.shuffle(order)
    slots = (
        (torch.tensor(order)[:, None] * PAGE + torch.arange(PAGE))
        .flatten()[:length]
        .to(torch.int32)
    )
    hist = []

    def split(tree, prompt, count):
        hist.append(prepare(tree, prompt, count, cuts))

    def run(arm):
        install(arms[arm])
        ts, marks = step(
            getattr(CACHE, QUAL), prompt, answer, slots, held or "cold", prepare=split
        )
        assert marks[0] == held
        return ts

    # Measure copies separately from timing. Cuts and all other setup are identical.
    totals = []
    for arm in (0, 1):
        with count_copies() as sizes:
            run(arm)
        totals.append((len(sizes), sum(sizes)))
    results = []
    gc.collect()
    gc.disable()
    try:
        first = 0
        for i in range(repeats + warmup):
            if i % 2 == 0:
                first = rng.randrange(2)
            row = np.zeros((2, 2))
            row[first] = run(first)
            row[1 - first] = run(1 - first)
            first = 1 - first
            if i >= warmup:
                results.append(row)
            if i % 4 == 3:
                gc.collect(0)
    finally:
        gc.enable()
        install(arms[1])
    assert all(x == hist[0] for x in hist)
    return hist[0] if hist else [], totals, np.array(results)


def run(a):
    arms = get_versions(a.base)
    torch.set_num_threads(1)
    rng = random.Random(a.seed)
    bootstrap = np.random.default_rng(a.seed)
    for n in a.length:
        h = (n - 8192) // PAGE * PAGE
        for d in a.depth:
            held = h if d else 0
            cuts = [(held * i // d) // PAGE * PAGE for i in range(1, d)]
            assert len(set(cuts)) == len(cuts)
            path, copies, x = walk(
                n, a.output, held, cuts, a.repeats, a.warmup, rng, arms
            )
            total = x.sum(2)
            diff = total[:, 0] - total[:, 1]
            ix = bootstrap.integers(len(diff), size=(5000, len(diff)))
            print(
                json.dumps(
                    dict(
                        n=n,
                        d=d,
                        depth=len(path),
                        copy_calls_and_units=copies,
                        median=np.median(total, 0).round(4).tolist(),
                        delta=round(float(np.median(diff)), 4),
                        ci=np.percentile(np.median(diff[ix], 1), [2.5, 97.5])
                        .round(4)
                        .tolist(),
                        by_stage=np.median(x, 0).round(4).tolist(),
                        pairs=x.tolist() if a.details else None,
                    )
                ),
                flush=True,
            )


@contextmanager
def setup():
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
        yield


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--length", type=int, nargs="+", default=[131073, 524289])
    p.add_argument("--depth", type=int, nargs="+", default=[0, 1, 4, 16, 64])
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--repeats", type=int, default=32)
    p.add_argument("--output", type=int, default=1025)
    p.add_argument("--seed", type=int, default=3194)
    p.add_argument("--details", action="store_true")
    args = p.parse_args()
    assert (
        args.warmup >= 0
        and args.repeats >= 2
        and args.warmup % 2 == args.repeats % 2 == 0
    )
    with setup():
        run(args)
