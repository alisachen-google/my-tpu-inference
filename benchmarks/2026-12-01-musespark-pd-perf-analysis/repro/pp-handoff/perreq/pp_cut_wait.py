"""Measure the work done while waiting for one bounded PP transfer to land.

Use from the serving checkout with PYTHONPATH=python:.:PERREQ. Pass the
parent Git revision to load the two original methods. There are no page
copies or TPU computations. Each trial times repeated polls at a fixed
point in one room. Compare before and after in alternating order.
"""

import argparse
import ast
import gc
import random
import statistics as stats
import subprocess
import time
from copy import deepcopy
from types import MethodType

from raiden_interval29 import make
from sglang_tpu.disaggregation.raiden import pool_transfer as pl

METHODS = ("maybe_start_pull", "_start_parts")


def parent(rev):
    path = "sglang_tpu/disaggregation/raiden/pool_transfer.py"
    code = subprocess.check_output(["git", "show", rev + ":" + path], text=True)
    tree = ast.parse(code)
    (cls,) = [
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "RaidenPoolTransfer"
    ]
    funcs = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in METHODS
    ]
    assert len(funcs) == len(METHODS)
    env = dict(vars(pl))
    exec(compile(ast.Module(funcs, []), path, "exec"), env)
    return [env[k] for k in METHODS]


def bind(pipe, pair):
    for name, f in zip(METHODS, pair, strict=True):
        setattr(pipe, name, MethodType(f, pipe))


def setup(rank):
    sched, _ = make(2, rank, 1, True)
    p = sched.disagg_decode_transfer_queue.queue[0].kv_mgr._pipeline
    r = p.receives[2]
    r.accepted = False
    r.ranks = set(range(8))
    r.sources = {i: dict(r.sources[0], rank=i) for i in r.ranks}
    return p, r


def part(r, i):
    return dict(
        pl._new_transfer_state(),
        sources={k: dict(v, cut=True, start=i, full=1) for k, v in r.sources.items()},
    )


def check(pipe, r, pairs):
    """Exercise retries, prior completion, partial arrivals and admission."""
    prog = []

    def decline(room, req, key=(), **kw):
        prog.append(key)
        return False

    orig = pipe._admit
    pipe._admit = decline
    rng = random.Random(166)
    try:
        for step in range(500):
            n = rng.randrange(1, 45)
            parts = {}
            indices = list(range(n))
            rng.shuffle(indices)
            r.sources[0]["start"] = n
            for i in indices:
                state = part(r, i)
                if i == n - 1:
                    # Unfinished cut so the closing transfer cannot start.
                    state.update(accepted=True)
                else:
                    state.update(done=rng.random() < 0.45, accepted=rng.random() < 0.4)
                    if rng.random() < 0.25:
                        state["future"] = True
                    if rng.random() < 0.25:
                        state["next_attempt"] = float("inf")
                    if rng.random() < 0.2:
                        state["sources"].pop(1)
                    if i < n // 2:
                        for v in state["sources"].values():
                            v["cut"] = False
                parts[i] = state
            result = []
            for pair in pairs:
                prog.clear()
                r.parts = deepcopy(parts)
                bind(pipe, pair)
                ret = pipe.maybe_start_pull(2)
                result.append((ret, list(prog), r.parts))
            assert result[0] == result[1]
    finally:
        pipe._admit = orig


def run(rank, pairs, iters):
    pipe, r = setup(rank)
    check(pipe, r, pairs)
    call = pl.RaidenPoolTransfer._is_cut
    for count in (2, 8, 24, 64, 128, 168):
        r.parts = {i: part(r, i) for i in range(count)}
        for i, s in r.parts.items():
            s.update(done=i < count // 2, accepted=i <= count // 2)
        vals = [[], []]
        visits = []
        for pair in pairs:
            observed = []
            bind(pipe, pair)

            def note(s):
                observed.append(id(s))
                return call(s)

            pipe._is_cut = note
            assert not pipe.maybe_start_pull(2)
            del pipe._is_cut
            visits.append(len(observed))
        for rep in range(12):
            for k in (0, 1) if rep % 2 == 0 else (1, 0):
                bind(pipe, pairs[k])
                poll = pipe.maybe_start_pull
                start = time.thread_time_ns()
                for _ in range(iters):
                    assert not poll(2)
                elapsed = time.thread_time_ns() - start
                if rep >= 2:
                    vals[k].append(elapsed / iters / 1e3)
        print(
            rank, count, *visits, *[round(stats.median(v), 3) for v in vals], flush=True
        )
    print("matched 500 alternative states", rank, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("parent")
    cli.add_argument("--iters", type=int, default=1000)
    a = cli.parse_args()
    pairs = [parent(a.parent), [getattr(pl.RaidenPoolTransfer, k) for k in METHODS]]
    gc.disable()
    try:
        print("rank parts old_visits new_visits old_us new_us", flush=True)
        for rank in (0, 1):
            run(rank, pairs, a.iters)
    finally:
        gc.enable()
