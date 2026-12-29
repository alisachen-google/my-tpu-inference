"""Measure DFlash input schedule and run the shipped synthetic Pallas product."""

import hashlib
import runpy

import numpy as np
from sglang_tpu.megakernels.dflash_megakernel.config import (
    DFlashMKConfig,
    dflash_vmem_budget_bytes,
)
from sglang_tpu.megakernels.dflash_megakernel.kernel import dflash_scratch_vmem_bytes
from sglang_tpu.megakernels.dflash_megakernel.weights import dflash_layer_tiles

t = runpy.run_path("test/registered/unit/plugins/test_dflash_draft_bf16_weights.py")
assert t["_HAS_JAX"]
for dtype in ("bfloat16", "fp8_e4m3"):
    for b in [1, 8, 14, 16]:
        cfg = DFlashMKConfig.for_muse_spark(
            b=b, tp=8, weight_dtype=dtype, kv_dtype="bfloat16"
        )
        tiles = dflash_layer_tiles(cfg) * cfg.n_layers
        sizes = [m.k_dim * m.tn * (4 // cfg.weight_k_per_word) for m in tiles]
        print(
            "schedule",
            dtype,
            b,
            cfg.rows,
            cfg.stream_depth,
            len(tiles),
            sum(sizes),
            sum(sizes[cfg.stream_depth :]),
            dflash_vmem_budget_bytes(cfg),
            dflash_scratch_vmem_bytes(cfg),
            flush=True,
        )
    for rows in (8, 16, 24, 32, 40, 48, 56, 64):
        arrays = t["TestBf16WeightStream"]()._run(dtype, rows)
        for j, kind in enumerate(["long", "short"]):
            out = arrays[j]
            ref = arrays[j + 2]
            assert np.isfinite(out).all() and np.max(np.abs(out)) > 0
            print(
                "values",
                dtype,
                rows,
                kind,
                out.size,
                hashlib.sha256(out.tobytes()).hexdigest(),
                float(np.max(np.abs(out - ref))),
                flush=True,
            )
