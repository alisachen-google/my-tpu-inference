"""Exercise scatter order in the exact local four-row decode loop with tagged data.

Run from this notes tree with two *trusted local* source paths. Only the pipeline
functions are compiled. NumPy stands in for Pallas references, staging buffers
and projection math so this test checks indexing and event order on the host.
"""

import argparse
import ast
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def definitions(path):
    tree = ast.parse(path.read_text())
    names = {"_p4_routes", "_run_pipelined_p4", "_scatter_p4"}
    selected = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    if len({n.name for n in selected}) != len(selected) or len(selected) < 2:
        raise ValueError("cannot identify unique pipeline functions")
    m = ast.Module(body=selected, type_ignores=[])
    return compile(m, str(path), "exec")


def fori(lo, hi, fn, value):
    for i in range(lo, hi):
        value = fn(i, value)
    return value


def trial(code, seed, count, quant, shift, nslot):
    rng = np.random.default_rng(seed)
    K = 8
    nrows = 64
    lo = seed % 7
    lengths = rng.integers(1, 5, size=2 * count + lo, dtype=np.int32)
    if count and seed % 4 == 0:
        lengths[lo:] = seed // 4 % 4 + 1
    offset = np.cumsum(np.r_[np.int32(0), lengths], dtype=np.int32)
    # Start the processed group near the end of a row of the SMEM table.
    offset += 125 - int(offset[lo])
    perm = rng.permutation(nrows * K).astype(np.int32)
    assert offset[-1] <= len(perm)
    table = dict(ex_off=offset, ex_cnt=lengths)
    expect = np.full((nrows, K, 3), -1, np.int32)
    actual = expect.copy()
    selections = []
    events = []
    schedule = []
    for e in range(lo, lo + 2 * count):
        for p in perm[offset[e] : offset[e + 1]]:
            r, slot = divmod(p, K)
            expect[r, slot] = [e + 1, r, 1 + e % nslot]
    for i in range(lo, lo + 2 * count, 2):
        schedule.extend(
            [
                ("wait", i % nslot),
                ("wait", (i + 1) % nslot),
                ("issue", i + nslot, i % nslot),
                ("issue", i + nslot + 1, (i + 1) % nslot),
            ]
        )

    def perm_at(index):
        if not offset[lo] <= index < offset[-1]:
            raise AssertionError("padding went out of bounds")
        selections.append(int(index))
        return perm[index]

    def w13(gather, slot, scale, *args):
        e = lo + sum(a[0] == "gather" for a in events)
        rows = gather(0, 1).reshape(-1)
        idx = perm[offset[e] : offset[e + 1]]
        assert slot == scale == e % nslot
        desired = np.pad(idx // K, (0, 4 - len(idx)), mode="edge")
        np.testing.assert_array_equal(rows, desired)
        events.append(("gather", slot))
        return e, rows

    def w2(hs, slot, scale, a, b, *args, compute_amax=False):
        e, rows = hs
        assert e % nslot == slot == scale and compute_amax == quant
        a[:4, 0] = e + 1
        a[:4, 1] = rows
        b[:4, 0] = 1 + slot
        return e + 1 if quant else None

    def pack(a, b, he, amax, c):
        if quant:
            assert np.all(amax == a[0, 0])
        return np.stack([a[:4, 0], a[:4, 1], b[:4, 0]], axis=-1).astype(np.int32)

    def tiles(hs, slot, scale, *args):
        assert quant
        e, rows = hs
        assert slot == scale == e % nslot
        return np.column_stack((np.full(4, e + 1), rows, np.full(4, slot + 1))), None

    def stage(hs, slot, scale, refs, *args, compute_amax, first_tiles):
        assert quant and compute_amax
        second, _ = tiles(hs, slot, scale)
        stacked = np.vstack((first_tiles, second))
        for f in refs:
            f[:, :3] = stacked
        return stacked[:, :1]

    def pack_both(refs, he, amax, c):
        assert c.y_quant
        for f in refs:
            assert np.all(amax == f[:, :1])
            np.testing.assert_array_equal(f[:, :3], refs[0][:, :3])
        return refs[0][:, :3].astype(np.int32)

    slots = SimpleNamespace(at=np.arange(nslot))
    scratch = {
        "w13s": slots,
        "w2s": slots,
        "acc": SimpleNamespace(at=np.zeros((32, 1024), np.float32)),
        "ysend": SimpleNamespace(at=actual),
        "xfull": np.arange(nrows, dtype=np.int32)[:, None],
    }
    env = dict(
        jnp=np,
        jax=SimpleNamespace(lax=SimpleNamespace(fori_loop=fori)),
        pl=SimpleNamespace(
            ds=lambda a, b: slice(a, a + b),
            when=lambda pred: lambda fn: fn() if pred else None,
        ),
        f32=np.float32,
        He=4096,
        Il=512,
        LANE=128,
        K=K,
        use_divmod=shift,
        divmod_nn=lambda p, k: (p >> 3, p & 7),
        c=SimpleNamespace(y_quant=quant, qblock=256),
        W13=slots,
        W2=slots,
        S=scratch,
        nslot=nslot,
        perm_at=perm_at,
        rget=lambda field, index: table[field][index],
        _slot_mod=lambda i: i % nslot,
        _slot_inc=lambda i, n: (i + n) % nslot,
        _scope=lambda name: nullcontext(),
        wait_expert=lambda s: events.append(("wait", s)),
        issue_one_direct=lambda e, s: events.append(("issue", e, s)),
        _pack_y_staged_f32=pack,
        _pack_y_staged_f32_pair=pack_both,
        _fp4_qblock_w2_tiles=tiles,
        _fp4_qblock_w2_stage_f32_8row=stage,
        _fp4_qblock_w13_packed=w13,
        _fp4_qblock_w2_stage_f32=w2,
    )
    exec(code, env)
    env["_run_pipelined_p4"](lo, count)
    np.testing.assert_array_equal(actual, expect)
    assert schedule == [e for e in events if e[0] != "gather"]
    assert sum(e[0] == "gather" for e in events) == 2 * count
    return len(selections), events


def main():
    p = argparse.ArgumentParser()
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    args = p.parse_args()
    old, new = definitions(args.before), definitions(args.after)
    numbers = Counter()
    for count in (0, 1, 2, 3, 7, 16, 32):
        for seed in range(32):
            quant = bool(seed & 1)
            shift = bool(seed & 2)
            nslot = 6 if seed < 16 else 4
            case = (seed, count, quant, shift, nslot)
            before, ea = trial(old, *case)
            after, eb = trial(new, *case)
            assert ea == eb
            assert before == (16 * count + 8 if count else 0)
            assert after == before
            numbers.update(trials=1, pairs=count, old=before, new=after)
    print(dict(numbers))


if __name__ == "__main__":
    main()
