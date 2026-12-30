"""Count W13 calls during isolated host-side TPU export with the served scale layout.

Run from the SGLang TPU checkout with the CPU test dependencies installed.
The calls are counted before device scheduling and hardware code generation.
"""

from collections import Counter
from pathlib import Path
import os
import runpy
from unittest.mock import patch

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

for line in Path("benchmark/tpu/recipe/muse_decode_bench.env").read_text().splitlines():
    if line.startswith("SGLANG_"):
        name, val = line.split("=", 1)
        os.environ[name] = val.strip('"')
os.environ["SGLANG_TPU_MUSE_MK_MAX_ROWS"] = "32"
defs = runpy.run_path(
    "test/registered/unit/hardware_backend/tpu/test_muse_megakernel_config.py"
)
_mock_tpu7x = defs["_mock_tpu7x"]
_q4_config = defs["_q4_config"]
from sglang_tpu.megakernels.muse_megakernel.common.dots import _fp4_qblock_w13_packed
from sglang_tpu.megakernels.muse_megakernel.common.scratch import (
    scratch_plan,
    tp_unstrided_scales,
)

cfg = _q4_config(8, 4)
print(
    "scale and scratch",
    tp_unstrided_scales(cfg),
    [
        (k, getattr(v, "shape", None), getattr(v, "dtype", None))
        for k, v in scratch_plan(cfg)
        if k in ("w13s", "acc")
    ],
)
original_dot = jnp.dot
for fused, split in [(False, False), (True, False), (True, True), (False, True)]:
    seen = Counter()

    def record(a, b, *args, **kwargs):
        seen[tuple(b.shape)] += 1
        return original_dot(a, b, *args, **kwargs)

    def w13(x, w, s, output):
        def gather(u, width):
            seen["gather"] += 1
            return jnp.concatenate(
                [x[pl.ds(i, 1), pl.ds(u, width)] for i in range(4)], axis=0
            )

        h = _fp4_qblock_w13_packed(
            gather, w, s, 4096, 512, 256, 4, fuse_gu=fused, split_gather=split
        )
        output[...] = jnp.concatenate([jnp.concatenate(h, axis=-1)] * 2, axis=0)

    with _mock_tpu7x(), patch.object(jnp, "dot", record):
        T = jax.ShapeDtypeStruct
        v = pl.BlockSpec(memory_space=pltpu.VMEM)
        fun = jax.jit(
            pl.pallas_call(
                w13,
                out_shape=T((8, 512), jnp.bfloat16),
                in_specs=[v, v, v],
                out_specs=v,
            )
        )
        exported = jax.export.export(fun, platforms=("tpu",))(
            T((32, 2048), jnp.uint32),
            T((512, 1024), jnp.uint32),
            T((2, 8, 1024), jnp.bfloat16),
        )
        st = exported.mlir_module()
        assert "tpu_custom_call" in st
        assert seen["gather"] == (8 if split else 4)
        assert seen[(256, 1024 if fused else 512)] == (16 if fused else 32)
        print("exports", fused, split, len(st), seen, flush=True)
