"""Export the pipelined TP4-row W2 from the checked-out Muse tree.

The custom call is exported for TPU on CPU. This does not run the hardware
compiler, measure cycles or verify MXU lowering.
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


def main():
    for line in (
        Path("benchmark/tpu/recipe/muse_decode_bench.env").read_text().splitlines()
    ):
        if line.startswith("SGLANG_"):
            key, val = line.split("=", 1)
            os.environ[key] = val.strip('"')
    os.environ["SGLANG_TPU_MUSE_MK_MAX_ROWS"] = "32"
    defs = runpy.run_path(
        "test/registered/unit/hardware_backend/tpu/test_muse_megakernel_config.py"
    )
    from sglang_tpu.megakernels.muse_megakernel.common.dots import (
        _fp4_qblock_w2_stage_f32,
    )
    from sglang_tpu.megakernels.muse_megakernel.common.scratch import scratch_plan

    cfg = defs["_q4_config"](8, 4)
    print(
        "scratch",
        [
            (k, getattr(v, "shape", None), getattr(v, "dtype", None))
            for k, v in scratch_plan(cfg)
            if k in ("w2s", "w2", "acc")
        ],
    )
    original = jnp.dot
    T = jax.ShapeDtypeStruct
    out = T((8, 1024), jnp.float32)
    v = pl.BlockSpec(memory_space=pltpu.VMEM)

    def projection(h, w, s, a, b, amax):
        hs = [h[pl.ds(i, 4), :] for i in (0, 4)]
        result = _fp4_qblock_w2_stage_f32(
            hs, w, s, a, b, 4096, 512, 256, compute_amax=True
        )
        amax[:, :] = jnp.concatenate((result, result), axis=0)

    def count(a, b, *args, **kwargs):
        seen[tuple(b.shape)] += 1
        return original(a, b, *args, **kwargs)

    for spec in (T((1, 4096), jnp.uint32), T((1, 8, 4096), jnp.bfloat16)):
        seen = Counter()
        with defs["_mock_tpu7x"](), patch.object(jnp, "dot", count):
            fun = jax.jit(
                pl.pallas_call(
                    projection,
                    out_shape=(out, out, T((8, 128), jnp.float32)),
                    in_specs=[v, v, v],
                    out_specs=(v, v, v),
                )
            )
            exp = jax.export.export(fun, platforms=("tpu",))(
                T((8, 256), jnp.bfloat16), T((64, 4096), jnp.uint32), spec
            )
            text = exp.mlir_module()
            assert "tpu_custom_call" in text
            assert sum(n * x * y for (x, y), n in seen.items()) == 4096 * 512
            print("export", spec, len(text), seen, flush=True)


if __name__ == "__main__":
    main()
