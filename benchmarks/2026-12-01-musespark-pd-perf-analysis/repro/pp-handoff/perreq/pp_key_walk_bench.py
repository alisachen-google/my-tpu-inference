"""Paired CPU timing for repeated FULL hits through segmented radix paths.

Run in a checkout with the proposed patch and pass its trusted parent.
The real Python tree uses a CPU slot tensor. Setup, controller, inserts that
create the path, and checks are outside timing. Tests use synthetic prompts.
"""

import argparse
import ast
import csv
import gc
import random
import sys
import time
from array import array
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore as Tree
from test_unified_radix_offsets import make_tree

REL = Path("python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py")
CHANGED = {
    "_insert_walk_step",
    "_finish_insert_walk_node",
    "_insert_commit_step",
    "insert_host",
    "_rotation_conflict",
    "_split_node",
    "_walk_span",
    "match_full_device_prefix",
}


def isolate(path):
    module = ast.parse((path / REL).read_text())
    (cls,) = [
        n
        for n in module.body
        if isinstance(n, ast.ClassDef) and n.name == Tree.__name__
    ]
    body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in CHANGED]
    assert len(body) == len(CHANGED)
    cls.body = [n for n in cls.body if n not in body]
    return ast.dump(module), body


def revisions(parent):
    before, functions = isolate(parent)
    assert before == isolate(Path.cwd())[0]
    scope = dict(Tree._insert_commit_step.__globals__)
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), str(parent / REL), "exec"),
        scope,
    )
    return [{k: scope[k] for k in CHANGED}, {k: getattr(Tree, k) for k in CHANGED}]


def switch(methods):
    for name, f in methods.items():
        setattr(Tree, name, f)


def device_insert(tree, ins):
    item = tree.begin_insert(ins)
    while item.result is None:
        item = tree.resume_insert()
    return item.result.prefix_len


def setup(n, depth):
    page = 256
    tree = make_tree(page)
    toks = array("q", range(n))
    slots = torch.arange(n, dtype=torch.int64)
    points = [(j + 1) * n // depth // page * page for j in range(depth)]
    assert points[-1] == n and len(set(points)) == depth
    start = 0
    for end in points:
        assert (
            device_insert(
                tree,
                InsertParams(
                    key=RadixKey(toks[:end]), value=slots[:end], prev_prefix_len=start
                ),
            )
            == start
        )
        start = end
    k = RadixKey(toks)
    ins = InsertParams(key=k, value=slots, prev_prefix_len=n)
    hashes = [""] * (n // page)
    return [
        ("device", lambda: device_insert(tree, ins)),
        (
            "host",
            lambda: tree.insert_host(tree.root_node.id, k, slots, hashes).prefix_len,
        ),
        ("pin", lambda: tree.match_full_device_prefix(k)[0]),
    ]


def copies(fn, n):
    previous = RadixKey.__getitem__
    totals = []

    def counted(k, item):
        x = previous(k, item)
        totals.append(len(x.token_ids) * x.token_ids.itemsize)
        return x

    with patch.object(RadixKey, "__getitem__", counted):
        assert fn() == n
    return sum(totals)


def bench(rev, op, n, count, warmup, rng):
    samples = []
    sizes = []
    for methods in rev:
        switch(methods)
        sizes.append(copies(op, n))
    first = [0, 1] * (count // 2)
    rng.shuffle(first)
    for i, arm in enumerate([0, 1] * (warmup // 2) + first):
        pair = [None, None]
        for side in (arm, 1 - arm):
            switch(rev[side])
            start = time.perf_counter_ns()
            out = op()
            pair[side] = (time.perf_counter_ns() - start) * 0.001
            assert out == n
        if i >= warmup:
            samples.append(pair)
    a, b = np.array(samples).T
    return dict(
        parent_us=np.median(a),
        candidate_us=np.median(b),
        paired_us=np.median(b - a),
        relative_pct=np.median((b / a - 1) * 100),
        faster=int((b < a).sum()),
        n=count,
        parent_key_bytes=sizes[0],
        candidate_key_bytes=sizes[1],
    )


def main(opts):
    torch.set_num_threads(1)
    rng = random.Random(opts.seed)
    rev = revisions(opts.parent)
    assert opts.reps % 2 == 0 and opts.warmup % 2 == 0
    writer = None
    before = gc.isenabled()
    try:
        gc.disable()
        for n in opts.lengths:
            for d in opts.depths:
                if n < d * 256:
                    continue
                switch(rev[0])
                calls = setup(n, d)
                for k, fn in calls:
                    gc.collect()
                    data = bench(rev, fn, n, opts.reps, opts.warmup, rng)
                    row = dict(
                        length=n,
                        depth=d,
                        operation=k,
                        **{
                            k: round(float(v), 4) if isinstance(v, np.floating) else v
                            for k, v in data.items()
                        },
                    )
                    if writer is None:
                        writer = csv.DictWriter(
                            sys.stdout, fieldnames=list(row), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
                    sys.stdout.flush()
    finally:
        switch(rev[1])
        if before:
            gc.enable()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parent", type=Path)
    p.add_argument("--seed", type=int, default=322)
    p.add_argument("--reps", type=int, default=32)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument(
        "--lengths", type=int, nargs="+", default=[32768, 131072, 393216, 786432]
    )
    p.add_argument("--depths", type=int, nargs="+", default=[1, 4, 16, 64])
    main(p.parse_args())
