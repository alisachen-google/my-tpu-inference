"""Trace the full per-device draft program without materializing model weights."""

import json
import sys
from collections import Counter

import jax
import jax.numpy as jnp
from sglang_tpu.megakernels.dflash_megakernel.config import (
    DFLASH_SMALL_ROWS,
    DFlashMKConfig,
)
from sglang_tpu.megakernels.dflash_megakernel.kernel import dflash_draft_call
from sglang_tpu.megakernels.dflash_megakernel.weights import (
    LAYER_WEIGHT_NAMES,
    dflash_layer_tiles,
)


def trace(bs, dtype, width=4):
    cfg = DFlashMKConfig.for_muse_spark(
        b=bs, tp=8, block_size=width, weight_dtype=dtype, kv_dtype="bfloat16"
    )
    rows = cfg.rows
    shapes = {
        "aconv": (cfg.hidden, cfg.conv_proj_out),
        "mconv": (cfg.hidden, cfg.conv_proj_out),
        "qkv": (cfg.hidden, cfg.qkv_dim),
        "o": (cfg.q_dim, cfg.hidden),
        "gate_up": (cfg.hidden, cfg.gate_up_dim),
        "down": (cfg.inter_local, cfg.hidden),
    }
    a = jax.ShapeDtypeStruct
    f8 = jnp.float8_e4m3fn
    fw = jnp.bfloat16 if dtype == "bfloat16" else f8
    operands = (
        a((bs,), jnp.int32),
        a((bs * cfg.max_pages_per_req,), jnp.int32),
        a((rows, cfg.hidden), jnp.bfloat16),
        a((rows, cfg.head_dim), jnp.float32),
        a((rows, cfg.head_dim), jnp.float32),
        a((cfg.n_layers, DFLASH_SMALL_ROWS, cfg.hidden), jnp.float32),
        a((8, cfg.hidden), jnp.float32),
        a((cfg.hidden, cfg.v_pad), f8),
        a((1, cfg.v_pad), jnp.float32),
        *(
            a(shapes[name], fw)
            for name in LAYER_WEIGHT_NAMES
            for _ in range(cfg.n_layers)
        ),
        *(
            a(
                (64, cfg.page_size, cfg.kv_heads_packed, cfg.kv_packing, cfg.head_dim),
                jnp.bfloat16,
            )
            for _ in range(cfg.n_layers)
        ),
    )
    fn = dflash_draft_call(cfg)
    closed = jax.make_jaxpr(fn, axis_env=[("model", 8)])(*operands)
    (eq,) = [q for q in closed.jaxpr.eqns if q.primitive.name == "pallas_call"]
    ir = eq.params["jaxpr"]
    if hasattr(ir, "jaxpr"):
        ir = ir.jaxpr
    loc = {x: k for k, x in enumerate(ir.invars)}
    ops = Counter()
    desc = []
    dots = []
    trace = []
    for k, m in enumerate(ir.eqns):
        key = m.primitive.name
        ops[key] += 1
        if key == "dot_general":
            dots.append([str(t.aval) for t in m.invars])
        if key not in ("dma_start", "dma_wait"):
            continue
        ref = loc.get(m.invars[0], -1)
        if 9 <= ref < 9 + 6 * cfg.n_layers:
            if key == "dma_start":
                desc.append([ref, len(dots)])
            trace.append([key, ref, len(dots)])
    tiles = dflash_layer_tiles(cfg) * cfg.n_layers
    expected = []
    for index, tl in enumerate(tiles):
        layer = index // (len(tiles) // cfg.n_layers)
        ref = 9 + LAYER_WEIGHT_NAMES.index(tl.name) * cfg.n_layers + layer
        expected += [ref] * (-(-tl.k_dim // (2048 * cfg.weight_k_per_word)))
    assert [x[0] for x in desc] == expected, (
        len(desc),
        len(expected),
        desc[:4],
        expected[:4],
    )
    assert [x[1] for x in trace if x[0] == "dma_wait"] == expected
    print(
        json.dumps(
            {
                "shape": [bs, dtype, width],
                "equations": len(ir.eqns),
                "ops": ops,
                "starts": desc,
                "events": trace,
                "dots": Counter(str(t) for t in dots),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    for v in sys.argv[1:]:
        bs, dtype, width = v.split(",")
        trace(int(bs), dtype, int(width))
