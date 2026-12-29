"""Export TP8 Pallas with TPU7x target metadata from a CPU host."""

import os

os.environ["JAX_NUM_CPU_DEVICES"] = "8"
os.environ["JAX_PLATFORMS"] = "cpu"
import json
import sys
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax import export
from jax.sharding import PartitionSpec as P
from sglang_tpu import pallas_export
from sglang_tpu.megakernels.dflash_megakernel import torch_ops
from sglang_tpu.megakernels.dflash_megakernel.config import (
    DFLASH_SMALL_ROWS,
    dflash_vmem_budget_bytes,
)
from sglang_tpu.megakernels.dflash_megakernel.kernel import dflash_scratch_vmem_bytes
from sglang_tpu.megakernels.dflash_megakernel.weights import (
    LAYER_WEIGHT_NAMES,
    dflash_layer_tiles,
)


def trace(bs, dtype, width=4, kv="bfloat16", sliced=True):
    cfg = torch_ops.draft_config(
        n_req=bs,
        tp=8,
        block_size=width,
        weight_dtype=torch.bfloat16 if dtype == "bfloat16" else torch.float8_e4m3fn,
        kv_dtype=torch.bfloat16 if kv == "bfloat16" else torch.float8_e4m3fn,
    )
    assert cfg.conv_slice == sliced, (cfg, sliced)
    rows = bs * width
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
        a((rows, cfg.head_dim // 2), jnp.float32),
        a((rows, cfg.head_dim // 2), jnp.float32),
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
                jnp.bfloat16 if kv == "bfloat16" else f8,
            )
            for _ in range(cfg.n_layers)
        ),
    )
    # Capture the real closure before the TorchTPU custom-op wrapper.
    with mock.patch.object(
        torch_ops, "_export_program", side_effect=lambda body, **kwargs: (body, kwargs)
    ):
        fn, meta = torch_ops._draft_callable(cfg)
    assert (
        meta["n_args"] == len(operands)
        and meta["n_out"] == 3
        and meta["n_kv"] == 0
        and meta["tp"] == 8
    )
    assert meta["key_meta"]["conv_slice"] == sliced
    assert "_cs" + str(int(sliced)) in meta["tag"]
    tiles = dflash_layer_tiles(cfg) * cfg.n_layers
    nbytes = sum(t.k_dim * t.tn * (4 // cfg.weight_k_per_word) for t in tiles)
    starts = sum(-(-t.k_dim // (2048 * cfg.weight_k_per_word)) for t in tiles)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ("model",))
    pm = jax.shard_map(
        fn,
        mesh=mesh,
        in_specs=(P("model"),) * len(operands),
        out_specs=(P("model"),) * 3,
        check_vma=False,
    )
    global_inputs = [a((8 * v.shape[0], *v.shape[1:]), v.dtype) for v in operands]
    with (
        mock.patch.object(
            pallas_export, "get_pallas_tpu_device_kind", return_value="TPU7x"
        ),
        pallas_export.tpu_info_for_cpu_export(),
    ):
        exported = export.export(jax.jit(pm), platforms=("tpu",))(*global_inputs)
        live = 8 * bs * (width - 1)
        assert exported.nr_devices == 8 and tuple(exported.platforms) == ("tpu",)
        assert [r.shape for r in exported.out_avals] == [
            (live, cfg.top_k),
            (live, cfg.top_k),
            (live, cfg.hidden),
        ]
        assert [r.dtype for r in exported.out_avals] == [
            jnp.int32,
            jnp.float32,
            jnp.bfloat16,
        ]
        print(
            json.dumps(
                {
                    "tag": meta["tag"],
                    "b": bs,
                    "rows": cfg.rows,
                    "dtype": dtype,
                    "width": width,
                    "kv": kv,
                    "slice": sliced,
                    "bytes": nbytes,
                    "tiles": len(tiles),
                    "starts": starts,
                    "scratch": dflash_scratch_vmem_bytes(cfg),
                    "budget": dflash_vmem_budget_bytes(cfg),
                    "size": len(exported.mlir_module_serialized),
                    "out": [str(x) for x in exported.out_avals],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        batch, width, kv, which, weight = arg.split(",")
        trace(int(batch), weight, int(width), kv, bool(int(which)))
