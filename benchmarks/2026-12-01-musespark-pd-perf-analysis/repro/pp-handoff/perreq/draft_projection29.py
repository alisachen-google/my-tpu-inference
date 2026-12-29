"""Compare the BF16 projection helper, before the two group-convolution consumers.

Execute on eight virtual CPU devices. The reference runs the original tiled
path once. The other call reads a disjoint output slice on each rank and
uses Coll's actual paired all-gather. No learned weights are needed.
"""

import os

os.environ["JAX_NUM_CPU_DEVICES"] = "8"
os.environ["JAX_PLATFORMS"] = "cpu"
import hashlib
import sys
from types import CellType, CodeType, FunctionType

import jax
import jax.numpy as jnp
import msgspec
import numpy as np
import sglang_tpu.megakernels.dflash_megakernel.kernel as k
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P
from sglang_tpu.megakernels.dflash_megakernel.config import (
    DFLASH_SMALL_ROWS,
    DFlashMKConfig,
)


# Use the nested production helper without modifying the checkout. The
# explicit bindings below are the free variables from its enclosing kernel.
def evaluate(rows, sliced, inputs, mode):
    tp = 8
    cfg = DFlashMKConfig.for_muse_spark(
        b=rows // 4,
        weight_dtype="bfloat16",
        kv_dtype="bfloat16",
        tp=tp,
        conv_slice=sliced,
    )
    body, _ = k.build_dflash_draft_kernel(cfg)
    (helper,) = [
        co
        for co in body.__code__.co_consts
        if isinstance(co, CodeType) and co.co_name == "run_conv_proj"
    ]
    cfg = msgspec.structs.replace(cfg, n_layers=1)
    tiles = tuple(t for t in k.dflash_layer_tiles(cfg) if t.name in ("aconv", "mconv"))
    plan = dict(k.dflash_scratch_plan(cfg))
    names = ["ring", "ring_sems", "conv_side0", "conv_side1"]
    if sliced:
        names += [
            "conv_send",
            "pad_aconv",
            "pad_mconv",
            "coll_ssems",
            "coll_rsems",
            "pair_ssems",
            "pair_rsems",
        ]

    def kernel(x, sm, a, b, out, *scratch):
        S = dict(zip(names, scratch, strict=True))
        S["lhs"] = x
        me = jax.lax.axis_index("model") if sliced else jnp.int32(0)
        coll = None
        if sliced:
            barrier = pltpu.get_barrier_semaphore()
            for d in range(1, tp):
                pl.semaphore_signal(barrier, device_id=(jnp.mod(me + d, tp),))
            pl.semaphore_wait(barrier, tp - 1)
            pads = {"aconv_ag": S["pad_aconv"], "mconv_ag": S["pad_mconv"]}
            coll = k.Coll(
                tp,
                me,
                "model",
                pads,
                S["coll_ssems"],
                S["coll_rsems"],
                order="xor",
                pair_ag=cfg.pair_ag,
                pair_ssems=S["pair_ssems"],
                pair_rsems=S["pair_rsems"],
            )
        if sliced:
            # The TPU interpreter cannot map a ref BitcastTransform to a DMA
            # range. Supply already packed HBM words on this side only.
            class Words:
                def __init__(self, ref):
                    self.ref = ref

                def bitcast(self, dtype):
                    assert self.ref.dtype == dtype
                    return self.ref

            a, b = Words(a), Words(b)
        ws = k._DFlashWeightStream(
            cfg=cfg,
            weights={"aconv": (a,), "mconv": (b,)},
            ring=S["ring"],
            sems=S["ring_sems"],
            tiles=tiles,
            me=me,
        )
        env = dict(
            vars(k),
            ws=ws,
            c=cfg,
            tp=tp,
            S=S,
            tiles=tiles,
            dot_tn_sub=256,
            rt=cfg.effective_row_tile,
            me=me,
            coll=coll,
        )
        run_conv_proj = FunctionType(
            helper,
            vars(k),
            closure=tuple(CellType(env[name]) for name in helper.co_freevars),
        )
        ws.prologue()
        for idx, name in enumerate(["aconv", "mconv"]):
            run_conv_proj(0, name, name + "_s", name + "_ag", sm)
            for side in range(2):
                # _expand_conv_delta_512 casts each input to BF16 before
                # multiplying by the one-hot expansion matrix.
                out[idx, :, pl.ds(side * 1024, 1024)] = (
                    S["conv_side" + str(side)][...]
                    .astype(jnp.bfloat16)
                    .astype(jnp.float32)
                )

    def run(*xs):
        return pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((2, rows, 2048), jnp.float32),
            in_specs=[
                pl.BlockSpec(memory_space=p)
                for p in (pltpu.VMEM, pltpu.VMEM, pltpu.HBM, pltpu.HBM)
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=[plan[n] for n in names],
            compiler_params=pltpu.CompilerParams(collective_id=817),
            interpret=pltpu.InterpretParams(
                dma_execution_mode=mode, detect_races=True, random_seed=29
            )
            if sliced
            else True,
        )(*xs)

    if sliced:

        def pack(w):
            u = w.view(np.uint16).astype(np.uint32)
            return u[::2] | (u[1::2] << 16)

        inputs = (*inputs[:2], *(pack(w) for w in inputs[2:]))
        mesh = jax.sharding.Mesh(np.array(jax.devices()), ("model",))
        run = jax.shard_map(
            run, mesh=mesh, in_specs=P(), out_specs=P("model"), check_vma=False
        )
    return np.asarray(jax.jit(run)(*inputs))


def check(rows, mode):
    g = np.random.default_rng(4100 + rows)

    def rand(shape):
        return np.asarray(g.standard_normal(shape, dtype=np.float32), jnp.bfloat16)

    x = rand((rows, 8192))
    w1, w2 = rand((8192, 2048)), rand((8192, 2048))
    inputs = (x, np.ones((DFLASH_SMALL_ROWS, 8192), np.float32), w1, w2)
    orig = evaluate(rows, False, inputs, mode)
    assert np.isfinite(orig).all() and np.max(np.abs(orig)) > 100
    expected = np.tile(orig, (8, 1, 1))
    print("reference", rows, hashlib.sha256(orig.tobytes()).hexdigest(), flush=True)
    sliced = evaluate(rows, True, inputs, mode)
    assert sliced.shape == expected.shape
    mismatches = (sliced != expected).sum()
    print(
        "rows",
        rows,
        "mode",
        mode,
        "total",
        expected.size,
        "mismatches",
        mismatches,
        "maxerr",
        np.max(np.abs(expected - sliced)),
        flush=True,
    )
    assert mismatches == 0


if __name__ == "__main__":
    check(int(sys.argv[1]), sys.argv[2])
