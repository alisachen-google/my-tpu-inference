"""Muse Spark PP8 prefill global-attention (batched RPA) Anvil JaxBenchCase.

Reproduces PP8 stage global attention (tp_size=1 per stage: 128 query heads, 16 KV heads,
head_dim=64, fp8 SEQ_ALONG_LANE KV pool, page_size=256, serving blocks 256:32:768:2,
transposed unshifted streaming softmax `RPAm-p256-b1-q256-k768-tr-spq-nm`).

Port of repro/bench_muse_prefill_rpa.py to a CPU-compiled JaxBenchCase, so that each case gets a
device time, the xprof op list and the schedule dumps.

Submit with vm_submit.sh (see ../references/anvil.md), for example
    base=muse_prefill_rpa_anvil.py
    "k512=muse_prefill_rpa_anvil.py --env SGLANG_TPU_FORCE_RPA_PREFILL_BLOCKS=256:32:512:2"

Switches take effect through --env, one sweep per setting:
    SGLANG_TPU_FORCE_RPA_PREFILL_BLOCKS=<query block>:<query compute chunk>:<key block>:<prefetch buffers>
    SGLANG_TPU_RPA_ABLATE=qk|exp|pv|pv8   (timing only, wrong numerics by design)
Results of the block shapes tried so far: ../references/detours.md, item A1.
"""
from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from anvil.agent_sdk.lib import (
    Bucket,
    JaxBenchCase,
    Unsupported,
    bucket_param,
    run_param,
)

SOURCE = {
    "repo": "alisachen-google/sglang-torchtpu",
    "branch": "musespark-pd-prefill-wb",
    "commit": "eb2d5df71c9760d89d085c34628fada3caf8955a",
}
TOPOLOGY = "2x2x1"

# Exact PP8 prefill role RPA env (agentx.py + agentic.py role="prefill").
# os.environ.setdefault lets sweep --env flags override any knob cleanly.
SERVING_ENV = {
    "SGLANG_TPU_USE_SEQ_ALONG_LANE_KV": "1",
    "SGLANG_TPU_FORCE_RPA_PREFILL_BLOCKS": "256:32:768:2",
    "SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK": "1",
    "SGLANG_TPU_RPA_NO_MAX": "1",
    "SGLANG_TPU_RPA_TRANSPOSED": "1",
    "SGLANG_TPU_RPA_SKIP_PAD_Q": "1",
    "SGLANG_TPU_RPA_SKIP_PAD_Q_GROUP": "256",
    "SGLANG_TPU_RPA_OUT_HEAD_NORM_EPS": "1e-05",
}
for _k, _v in SERVING_ENV.items():
    os.environ.setdefault(_k, _v)

Q_HEADS = 128
KV_HEADS = 16
HEAD_DIM = 64
PAGE = 256
KV_PACK = 4  # fp8: 4 elements per 32-bit word
MAX_CONTEXT = 1048576
PAGES_PER_SEQ = MAX_CONTEXT // PAGE  # 4096 pages (+ page 0 padding = 4097 total)
SM_SCALE = 0.125  # 1 / sqrt(64)
FP8 = jnp.float8_e4m3fn
BF16 = jnp.bfloat16


@dataclass(frozen=True, order=True)
class PrefillRpaBucket(Bucket):
    rows: int = bucket_param("query rows per prefill chunk (4096)")
    context: int = run_param("cached context tokens before this chunk")


def _hash(shape: tuple[int, ...], salt: int) -> jax.Array:
    i = jnp.zeros(shape, jnp.uint32)
    for d in range(len(shape)):
        i = i * jnp.uint32(shape[d]) + jax.lax.broadcasted_iota(jnp.uint32, shape, d)
    x = i * jnp.uint32(2654435761) + jnp.uint32(salt * 40503 + 1)
    x = x ^ (x >> 15)
    x = x * jnp.uint32(2246822519)
    return x ^ (x >> 13)


def _unit(shape: tuple[int, ...], salt: int) -> jax.Array:
    return (_hash(shape, salt) >> 8).astype(jnp.float32) / 2.0**23 - 1.0


class MusePrefillRpa(JaxBenchCase):
    MODEL: ClassVar[object] = "muse-spark-pp8-prefill-global-rpa"
    BUCKET: ClassVar[type[PrefillRpaBucket]] = PrefillRpaBucket
    DONATE_INPUTS: ClassVar[bool] = True
    GRID: ClassVar[dict[str, list[Any]]] = {
        "rows": [4096],
        "context": [30000, 172000, 580000],
        "llo": ["all"],
        "xprof": ["all"],
    }

    def mesh(self, devices: Sequence[jax.Device]) -> jax.sharding.Mesh:
        # PP8 stage runs single-device attention (tp=1, all 128 Q / 16 KV heads on 1 core).
        return jax.sharding.Mesh(np.asarray(sorted(devices, key=lambda d: d.id)[:1]), ("x",))

    def bucket(self, shape: PrefillRpaBucket) -> PrefillRpaBucket:
        if shape.rows <= 0 or shape.rows % 128 != 0:
            raise Unsupported(f"rows={shape.rows}: must be a positive multiple of 128")
        if shape.context < 0 or shape.context + shape.rows > MAX_CONTEXT:
            raise Unsupported(
                f"context={shape.context} + rows={shape.rows} exceeds MAX_CONTEXT={MAX_CONTEXT}"
            )
        return PrefillRpaBucket(rows=shape.rows, context=0)

    def warm(self) -> None:
        pass

    def input_specs(self, mesh: jax.sharding.Mesh, bucket: PrefillRpaBucket) -> Any:
        rep = NamedSharding(mesh, P())
        kv_shape = (PAGES_PER_SEQ + 1, KV_HEADS * 2, HEAD_DIM // KV_PACK, KV_PACK, PAGE)
        return {
            "q": jax.ShapeDtypeStruct((bucket.rows, Q_HEADS, HEAD_DIM), BF16, sharding=rep),
            "k": jax.ShapeDtypeStruct((bucket.rows, KV_HEADS, HEAD_DIM), FP8, sharding=rep),
            "v": jax.ShapeDtypeStruct((bucket.rows, KV_HEADS, HEAD_DIM), FP8, sharding=rep),
            "kv_cache": jax.ShapeDtypeStruct(kv_shape, FP8, sharding=rep),
            "kv_lens": jax.ShapeDtypeStruct((1,), jnp.int32, sharding=rep),
            "page_indices": jax.ShapeDtypeStruct((PAGES_PER_SEQ,), jnp.int32, sharding=rep),
            "cu_q_lens": jax.ShapeDtypeStruct((2,), jnp.int32, sharding=rep),
            "distribution": jax.ShapeDtypeStruct((3,), jnp.int32, sharding=rep),
        }

    def init_inputs(
        self,
        mesh: jax.sharding.Mesh,
        bucket: PrefillRpaBucket,
        run_params: Mapping[str, jax.Array],
    ) -> Any:
        context = run_params["context"]
        specs = self.input_specs(mesh, bucket)
        # Unit-normalized Q + bounded K/V matches QK-normed serving geometry (safe under no_max=1).
        q_raw = _unit(specs["q"].shape, 1)
        q_norm = jnp.sqrt(jnp.sum(q_raw * q_raw, axis=-1, keepdims=True) + 1e-6)
        q = (q_raw / q_norm).astype(BF16)
        k = (_unit(specs["k"].shape, 2) * 0.25).astype(FP8)
        v = (_unit(specs["v"].shape, 3) * 0.25).astype(FP8)
        # Repeat a small 16-page seed into the 4097-page pool so init compiles fast without PRNG bloat.
        seed_shape = (16,) + specs["kv_cache"].shape[1:]
        seed = (_unit(seed_shape, 4) * 0.25).astype(FP8)
        reps = -(-specs["kv_cache"].shape[0] // 16)
        kv_cache = jnp.tile(seed, (reps, 1, 1, 1, 1))[: specs["kv_cache"].shape[0]]
        return {
            "q": q,
            "k": k,
            "v": v,
            "kv_cache": kv_cache,
            "kv_lens": jnp.array([context + bucket.rows], dtype=jnp.int32),
            # Page 0 is padding; live pages are 1..PAGES_PER_SEQ (matches bench_muse_prefill_rpa.py).
            "page_indices": jnp.arange(1, PAGES_PER_SEQ + 1, dtype=jnp.int32),
            "cu_q_lens": jnp.array([0, bucket.rows], dtype=jnp.int32),
            # One MIXED sequence (same pass as serving extend).
            "distribution": jnp.array([0, 0, 1], dtype=jnp.int32),
        }

    def forward(self, weights: Any, inputs: Any, bucket: PrefillRpaBucket) -> Any:
        from sglang_tpu.attention.pallas.batched_rpa import configs, wrapper

        out, new_kv_cache = wrapper.ragged_paged_attention(
            inputs["q"],
            inputs["k"],
            inputs["v"],
            inputs["kv_cache"],
            inputs["kv_lens"],
            inputs["page_indices"],
            inputs["cu_q_lens"],
            inputs["distribution"],
            sm_scale=SM_SCALE,
            k_scale=1.0,
            v_scale=1.0,
            use_causal_mask=True,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        )
        return out, {**inputs, "kv_cache": new_kv_cache}

    def describe(self, b: PrefillRpaBucket) -> str:
        blk = os.environ.get("SGLANG_TPU_FORCE_RPA_PREFILL_BLOCKS", "")
        ab = os.environ.get("SGLANG_TPU_RPA_ABLATE", "")
        nm = os.environ.get("SGLANG_TPU_RPA_NO_MAX", "")
        return f"pp8_rpa rows={b.rows} blocks={blk} nm={nm} ablate={ab or 'none'}"
