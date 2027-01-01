"""CPU TPU interpreter for the four-slab expert ring with full compact weights.

Use uint32 views prepared on input for packed words; the interpreter's race
detector does not handle bitcast/reshape of an already-indexed ref. This is
an asynchronous transfer and ownership check. No model weights are needed.
"""

import gc
import importlib
import sys
from dataclasses import dataclass
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import msgspec
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from sglang_tpu.megakernels.muse_megakernel.decode.tp import tiled_moe as tm
from test_muse_megakernel_config import (
    _FP8_SAL,
    _KINDS,
    _config,
    _megakernel,
    ops,
    tpu_envs,
)


def get(n_req):
    mk = _megakernel(expert_groups=ops.expert_groups_of(_KINDS, 15))
    with (
        tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
        tpu_envs.SGLANG_TPU_MUSE_MK_DEV_BASE_STEP_MAX_ROWS.override(24),
    ):
        return msgspec.structs.replace(
            _config(mk, 8, n_req, **_FP8_SAL), vec_route=False
        )


runtime = importlib.import_module(
    "jax._src.pallas.mosaic.interpret.interpret_pallas_call"
)


@dataclass
class Packed:
    ref: object
    shape: tuple
    dtype: object

    @property
    def at(self):
        return self

    def __getitem__(self, index):
        if isinstance(index, tuple):
            return self.ref.at[index]
        return Packed(self.ref.at[index], self.shape[1:], self.dtype)

    def bitcast(self, dtype):
        assert dtype == self.dtype
        return self.ref

    def reshape(self, *shape):
        assert self.shape == shape
        return self.ref


class Flat:
    # W13 slots are consecutive. The original merged wait refers to the
    # complete ring as [slots*512,1024]. Supply this view without reshaping.
    def __init__(self, ref, rows):
        self.ref = ref
        self.rows = rows

    @property
    def at(self):
        return self

    def __getitem__(self, item):
        e, row, col = item
        assert row.start == 0 and row.size == self.rows
        return self.ref.at[pl.ds(e * self.rows, self.rows), col]

    def reshape(self, *shape):
        assert self.ref.shape == shape, (self.ref.shape, shape)
        return self.ref


def check(n_req, nt, mode, staged):
    cfg = get(n_req)
    slots = cfg.expert_depth + 1
    He, Il = cfg.expert_hidden, cfg.inter_local
    assert tm.tp_unstrided_scales(cfg)
    dtype = [jnp.uint32, jnp.bfloat16, jnp.uint32, jnp.uint32]
    shapes = [
        (He // tm.FP4_PACK, 2 * Il),
        (2, 8, 2 * Il),
        (Il // tm.FP4_PACK, He),
        (1, He),
    ]
    n = max(nt, slots + 2)
    order = np.arange(n - 1, -1, -1, dtype=np.int32)
    rng = np.random.default_rng(9012 + nt)
    src = [
        jnp.asarray(rng.integers(0, 256, size=(n, *sh), dtype=np.uint32), dt)
        for sh, dt in zip(shapes, dtype)
    ]
    scratch = [
        pltpu.VMEM((slots * sh[0], sh[1]) if ix == 0 else (slots, *sh), dt)
        for ix, (sh, dt) in enumerate(zip(shapes, dtype))
    ]
    result = tuple(jax.ShapeDtypeStruct((nt, *sh), dt) for sh, dt in zip(shapes, dtype))

    def kernel(*args):
        a, b, c, d, sem = args[8:]
        dst = args[4:8]
        refs = tuple(
            Packed(x, (n, *sh), dt) for x, sh, dt in zip(args[:4], shapes, dtype)
        )
        r13 = Flat(a, shapes[0][0])
        scratch_slots = dict(w13=r13, w13s=b, w2=c, w2s=d, w13_sems=sem)
        k = SimpleNamespace(
            c=cfg,
            S=scratch_slots,
            He=He,
            Il=Il,
            kind_layers={"fp4": [1]},
            layer_ex={1: (refs, None)},
            group_lo=set(),
        )
        k.rget = lambda key, j: n - 1 - j
        io = tm.expert_io_tiled(k, 1, "fp4", nt)
        assert io[0] == slots and io[-3]
        wait = io[6]
        issue = io[-2]

        def read13(j):
            sl = j % slots
            dst[0][j] = a[pl.ds(sl * shapes[0][0], shapes[0][0]), :]
            dst[1][j] = b[sl]

        def read2(j):
            sl = j % slots
            dst[2][j] = c[sl]
            dst[3][j] = d[sl]

        for i in range(0, nt, 2):
            pair = list(range(i, min(nt, i + 2)))
            for j in pair:
                wait(j % slots)
            for j in pair:
                read13(j)
            if staged and len(pair) == 2:
                for j in pair:
                    issue(j + slots, j % slots, j_parts=(0, 1))
            for j in pair:
                read2(j)
                if staged and len(pair) == 2:
                    issue(j + slots, j % slots, j_parts=(2, 3))
                else:
                    issue(j + slots, j % slots)

    call = pl.pallas_call(
        kernel,
        out_shape=result,
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 4,
        scratch_shapes=(*scratch, pltpu.SemaphoreType.DMA((slots,))),
        interpret=pltpu.InterpretParams(
            dma_execution_mode=mode, detect_races=True, buffer_bounds="logical"
        ),
    )
    outputs = call(*src)
    size = 0
    for v, r in zip(outputs, src):
        y = np.asarray(v)
        ref = np.asarray(r)[order[:nt]]
        np.testing.assert_array_equal(y.view(np.uint8), ref.view(np.uint8))
        size += y.nbytes
    assert runtime.races is not None and not runtime.races.races_found
    print(n_req, slots, nt, mode, int(staged), size, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        check(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], bool(int(sys.argv[4])))
    else:
        n = int(sys.argv[1])
        slots = get(n).expert_depth + 1
        for nt in sorted(
            set(
                [
                    1,
                    2,
                    slots - 1,
                    slots,
                    slots + 1,
                    slots + 2,
                    2 * slots - 1,
                    2 * slots,
                    2 * slots + 1,
                    3 * slots + 1,
                ]
            )
        ):
            for mode in ("on_wait", "eager"):
                for stage in (False, True):
                    check(n, nt, mode, stage)
                jax.clear_caches()
                gc.collect()
