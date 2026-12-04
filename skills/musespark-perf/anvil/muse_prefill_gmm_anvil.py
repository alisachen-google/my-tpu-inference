"""Muse Spark PP8 prefill expert grouped matmul (gmm_v2) Anvil JaxBenchCase.

Reproduces one PP8 stage layer of stock Pallas gmm_v2 (ep=1: all 256 NVFP4 experts on 1 core,
4096 tokens x top-8 = 32,768 rows, hidden=4096, inter=4096, serving tiles 192x4096x2048):
  call=1: gmm1 [8T, 4096] x w13 [256, 4096, 8192] with fused SiLU -> [8T, 4096]
  call=2: gmm2 [8T, 4096] x w2  [256, 4096, 4096]                 -> [8T, 4096]

Modes (compile bucket param) directly answer PREFILL_PD_OPTIMIZATION.md section 4.3:
  mode=0: serving W4A16 (uint8 packed FP4 + int32 bf16-pair group-16 scales, VMEM dequant)
  mode=1: pre-converted BF16 weights bound check (zero dequant cost; isolates dequant overhead)
  mode=2: QBLOCK=256 W4A8 (uint8 packed FP4 + bf16 [256, 16, 1, N] scales, FP8 MXU path)

Submit with vm_submit.sh (see ../references/anvil.md): gmm=muse_prefill_gmm_anvil.py

Tile override (optional, one sweep per setting):
    --env GMM_BENCH_TILES=256,4096,2048
Results: ../references/detours.md, items X7 and X8.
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

EXPERTS = 256
TOPK = 8
HE = 4096
INTER = 4096
GROUP_SERVING = 16
GROUP_QBLOCK = 256
SEED_E = 16
BF16 = jnp.bfloat16

MODE_NAMES = {
    0: "w4a16_g16_pairs",
    1: "bf16_preconv_bound",
    2: "w4a8_qblock256",
}


@dataclass(frozen=True, order=True)
class PrefillGmmBucket(Bucket):
    mode: int = bucket_param("0=serving W4A16 g16, 1=preconverted BF16 bound, 2=W4A8 qblock256")
    call: int = bucket_param("1=gmm1_silu, 2=gmm2")
    tokens: int = bucket_param("prefill chunk tokens (4096)")
    skew: int = run_param("routing popularity skew x10 (0=uniform, 5=skew0.5, 10=skew1.0)")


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


def _uniform01(shape: tuple[int, ...], salt: int) -> jax.Array:
    u = (_hash(shape, salt) >> 8).astype(jnp.float32) / 2.0**24
    return jnp.clip(u, 1e-6, 1.0 - 1e-6)


def _parse_tiles(mode: int) -> tuple[int, int, int] | None:
    """(tile_m, tile_k, tile_n), or None to let gmm_v2 size the tiles itself."""
    raw = os.environ.get("GMM_BENCH_TILES", "").strip()
    if raw:
        tm, tk, tn = (int(x) for x in raw.split(","))
        return tm, tk, tn
    if mode == 0:
        return (192, 4096, 2048)  # the serving pin for W4A16 (GMM_V2_TUNED_BLOCK_SIZES)
    if mode == 2:
        return (256, 4096, 2048)  # block-256 fp4 tiles the megakernel README reports for SP + EP
    # bf16 weights: a [4096, 2048] tile is 16 MiB per weight buffer, so the serving shape may not
    # fit VMEM; gmm_v2's own tiling picks one that does.
    return None


class MusePrefillGmm(JaxBenchCase):
    MODEL: ClassVar[object] = "muse-spark-pp8-prefill-gmm-v2"
    BUCKET: ClassVar[type[PrefillGmmBucket]] = PrefillGmmBucket
    DONATE_INPUTS: ClassVar[bool] = False
    GRID: ClassVar[dict[str, list[Any]]] = {
        "mode": [0, 1, 2],
        "call": [1, 2],
        "tokens": [4096],
        "skew": [0, 5],
        "llo": ["all"],
        "xprof": ["all"],
    }

    def mesh(self, devices: Sequence[jax.Device]) -> jax.sharding.Mesh:
        # PP8 stage holds all 256 experts on 1 core (ep=1).
        return jax.sharding.Mesh(np.asarray(sorted(devices, key=lambda d: d.id)[:1]), ("x",))

    def bucket(self, shape: PrefillGmmBucket) -> PrefillGmmBucket:
        if shape.mode not in MODE_NAMES:
            raise Unsupported(f"mode={shape.mode}: valid {sorted(MODE_NAMES)}")
        if shape.call not in (1, 2):
            raise Unsupported(f"call={shape.call}: 1=gmm1_silu, 2=gmm2")
        if shape.tokens <= 0 or shape.tokens % 128 != 0:
            raise Unsupported(f"tokens={shape.tokens}: must be a positive multiple of 128")
        return PrefillGmmBucket(mode=shape.mode, call=shape.call, tokens=shape.tokens, skew=0)

    def warm(self) -> None:
        pass

    def input_specs(self, mesh: jax.sharding.Mesh, bucket: PrefillGmmBucket) -> Any:
        rep = NamedSharding(mesh, P())
        m = bucket.tokens * TOPK
        n_out = 2 * INTER if bucket.call == 1 else HE
        specs: dict[str, jax.ShapeDtypeStruct] = {
            "lhs": jax.ShapeDtypeStruct((m, HE), BF16, sharding=rep),
            "group_sizes": jax.ShapeDtypeStruct((EXPERTS,), jnp.int32, sharding=rep),
        }
        if bucket.mode == 1:
            specs["rhs"] = jax.ShapeDtypeStruct((EXPERTS, HE, n_out), BF16, sharding=rep)
        elif bucket.mode == 0:
            specs["rhs"] = jax.ShapeDtypeStruct((EXPERTS, HE // 2, n_out), jnp.uint8, sharding=rep)
            # int32 bf16 pairs: [256, (4096/16)/2, N] = [256, 128, N]
            specs["rhs_scale"] = jax.ShapeDtypeStruct(
                (EXPERTS, HE // (GROUP_SERVING * 2), n_out), jnp.int32, sharding=rep
            )
        else:
            specs["rhs"] = jax.ShapeDtypeStruct((EXPERTS, HE // 2, n_out), jnp.uint8, sharding=rep)
            # QBLOCK=256 W4A8 rank-4 scales: [256, 16, 1, N]
            specs["rhs_scale"] = jax.ShapeDtypeStruct(
                (EXPERTS, HE // GROUP_QBLOCK, 1, n_out), BF16, sharding=rep
            )
        return specs

    def init_inputs(
        self,
        mesh: jax.sharding.Mesh,
        bucket: PrefillGmmBucket,
        run_params: Mapping[str, jax.Array],
    ) -> Any:
        skew_x10 = run_params["skew"]
        specs = self.input_specs(mesh, bucket)
        n_out = 2 * INTER if bucket.call == 1 else HE
        reps = EXPERTS // SEED_E

        # Routing group_sizes: uniform when skew==0, Gumbel top-8 of skewed popularity otherwise.
        sigma = skew_x10.astype(jnp.float32) * 0.1
        # Box-Muller normal logits [EXPERTS] from deterministic uniform hash.
        u1 = _uniform01((EXPERTS,), 31)
        u2 = _uniform01((EXPERTS,), 32)
        pop_logits = sigma * jnp.sqrt(-2.0 * jnp.log(u1)) * jnp.cos(2.0 * jnp.pi * u2)
        gumbel_u = _uniform01((bucket.tokens, EXPERTS), 33)
        scores = pop_logits[None, :] - jnp.log(-jnp.log(gumbel_u))
        _, top_ids = jax.lax.top_k(scores, TOPK)
        skew_gs = jnp.bincount(top_ids.reshape(-1), length=EXPERTS).astype(jnp.int32)
        unif_gs = jnp.full((EXPERTS,), bucket.tokens * TOPK // EXPERTS, dtype=jnp.int32)
        group_sizes = jnp.where(skew_x10 == 0, unif_gs, skew_gs)

        lhs = (_unit(specs["lhs"].shape, 1) * 0.5).astype(BF16)
        out: dict[str, jax.Array] = {"lhs": lhs, "group_sizes": group_sizes}

        if bucket.mode == 1:
            seed_w = (_unit((SEED_E, HE, n_out), 2) * 0.05).astype(BF16)
            out["rhs"] = jnp.tile(seed_w, (reps, 1, 1))
        elif bucket.mode == 0:
            seed_w = (_hash((SEED_E, HE // 2, n_out), 2) & jnp.uint32(0xFF)).astype(jnp.uint8)
            out["rhs"] = jnp.tile(seed_w, (reps, 1, 1))
            blocks = HE // GROUP_SERVING
            s_bf16 = (0.01 * (1.0 + _uniform01((SEED_E, blocks // 2, n_out, 2), 3))).astype(BF16)
            # Word j holds the bf16 scale of K block 2j in its low half and 2j + 1 in its high
            # half. Built from same-width bitcasts only (no 16 -> 32 bit bitcast on the runner).
            bits = jax.lax.bitcast_convert_type(s_bf16, jnp.uint16).astype(jnp.uint32)
            s_pairs = jax.lax.bitcast_convert_type(bits[..., 0] | (bits[..., 1] << 16), jnp.int32)
            out["rhs_scale"] = jnp.tile(s_pairs, (reps, 1, 1))
        else:
            seed_w = (_hash((SEED_E, HE // 2, n_out), 2) & jnp.uint32(0xFF)).astype(jnp.uint8)
            out["rhs"] = jnp.tile(seed_w, (reps, 1, 1))
            blocks = HE // GROUP_QBLOCK
            s_seed = (0.01 * (1.0 + _uniform01((SEED_E, blocks, 1, n_out), 3))).astype(BF16)
            out["rhs_scale"] = jnp.tile(s_seed, (reps, 1, 1, 1))
        return out

    def forward(self, weights: Any, inputs: Any, bucket: PrefillGmmBucket) -> Any:
        from sglang_tpu.moe.pallas import gmm_v2 as G

        pinned = _parse_tiles(bucket.mode)
        tiles = (
            G.TileSizes(tile_m=pinned[0], tile_k=pinned[1], tile_n=pinned[2])
            if pinned
            else G.calculate_tiling
        )
        fuse_act = "silu" if bucket.call == 1 else None
        packed_fp4 = bucket.mode in (0, 2)
        return G.gmm_v2(
            lhs=inputs["lhs"],
            rhs=inputs["rhs"],
            group_sizes=inputs["group_sizes"],
            rhs_scale=inputs.get("rhs_scale"),
            zero_initialize=True,
            preferred_element_type=BF16,
            tile_info=tiles,
            fuse_act=fuse_act,
            packed_fp4=packed_fp4,
            maybe_quantize_lhs=True,
        )

    def describe(self, b: PrefillGmmBucket) -> str:
        pinned = _parse_tiles(b.mode)
        call_name = "gmm1_silu" if b.call == 1 else "gmm2"
        return f"pp8_gmm {MODE_NAMES[b.mode]} {call_name} T={b.tokens} tiles={pinned or 'auto'}"
