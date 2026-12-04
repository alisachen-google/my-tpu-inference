"""Muse Spark PP8 prefill expert gmm_v2: FP4 weights requantized to e4m3 in VMEM (W4A8) vs serving.

Same geometry as muse_prefill_gmm_anvil.py (all 256 NVFP4 experts on one core,
4096 tokens x top-8 = 32,768 rows, hidden 4096, inter 4096):
  call=1: gmm1 [8T, 4096] x w13 [256, 4096, 8192] with fused SiLU -> [8T, 4096]
  call=2: gmm2 [8T, 4096] x w2  [256, 4096, 4096]                 -> [8T, 4096]

mode (compile):
  0: serving W4A16 (packed FP4 + bf16-pair group-16 scales, VMEM dequant, bf16 x bf16 matmul)
  3: FP4 code x group scale rounded to e4m3 in VMEM, e4m3 activations in 512-wide K blocks
  4: same, one activation scale per row over the whole K tile (one partial per column group)
Modes 3 and 4 need patches/gmm_fp4_requant.patch (lets gmm_v2's requantize path take packed FP4).

All modes compute with the same logical weights: code x s_norm x cs, where cs is a power of two,
so the serving scales s = s_norm x cs are exact in bf16.

experts (compile): 256 = timing bucket. Its reference is the serving kernel (mode 0) on the same
inputs, so the reported ref error is "variant vs serving", worst row (max abs diff / max abs).
experts = 16 is an accuracy bucket, not a timing one: forward returns 1 + metric for
  out0 serving vs f32 reference (low nibble = even k)   out1 serving vs f32 reference (other order)
  out2 variant vs f32 reference (low nibble = even k)   out3 variant vs f32 reference (other order)
  out4 variant vs serving, rms                          out5 variant vs serving, worst row
and the reference returns ones, so each part's reported error is the metric itself. Whichever of
out0 / out1 is small tells which nibble order the kernel uses; read out2 / out3 accordingly.

Result (../references/detours.md, items X9 and X10): slower than serving and less accurate.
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
    "patch": "gmm_fp4_requant.patch",
}
TOPOLOGY = "2x2x1"

EXPERTS_FULL = 256
EXPERTS_ACC = 16
TOPK = 8
HE = 4096
INTER = 4096
GROUP = 16  # served NVFP4 scale block along K
SEED_E = 16
CS = 2.0**-7  # channel scale (power of two)
BF16 = jnp.bfloat16
F32 = jnp.float32

MODE_NAMES = {0: "w4a16_serving", 3: "fp4_to_e4m3_lhs512", 4: "fp4_to_e4m3_lhsrow"}
LHS_QBLOCK = {3: 512, 4: HE}
TILE_M = int(os.environ.get("GMM_BENCH_TM", "192"))


@dataclass(frozen=True, order=True)
class GmmE4m3Bucket(Bucket):
    mode: int = bucket_param("0=serving W4A16, 3=e4m3 requant lhs block 512, 4=e4m3 requant lhs row scale")
    call: int = bucket_param("1=gmm1_silu, 2=gmm2")
    tn: int = bucket_param("tile_n (2048 serving, 1024)")
    experts: int = bucket_param("256=timing, 16=accuracy metrics")
    tokens: int = bucket_param("prefill chunk tokens (4096)")
    skew: int = run_param("routing popularity skew x10 (0=uniform, 5=skew0.5); ignored when experts=16")


def _hash(shape: tuple[int, ...], salt: int) -> jax.Array:
    i = jnp.zeros(shape, jnp.uint32)
    for d in range(len(shape)):
        i = i * jnp.uint32(shape[d]) + jax.lax.broadcasted_iota(jnp.uint32, shape, d)
    x = i * jnp.uint32(2654435761) + jnp.uint32(salt * 40503 + 1)
    x = x ^ (x >> 15)
    x = x * jnp.uint32(2246822519)
    return x ^ (x >> 13)


def _unit(shape: tuple[int, ...], salt: int) -> jax.Array:
    return (_hash(shape, salt) >> 8).astype(F32) / 2.0**23 - 1.0


def _uniform01(shape: tuple[int, ...], salt: int) -> jax.Array:
    u = (_hash(shape, salt) >> 8).astype(F32) / 2.0**24
    return jnp.clip(u, 1e-6, 1.0 - 1e-6)


def _pack_pairs(s_bf16: jax.Array) -> jax.Array:
    """[..., blocks / 2, n, 2] bf16 -> int32 words: block 2j in the low half, 2j + 1 in the high."""
    bits = jax.lax.bitcast_convert_type(s_bf16, jnp.uint16).astype(jnp.uint32)
    return jax.lax.bitcast_convert_type(bits[..., 0] | (bits[..., 1] << 16), jnp.int32)


def _unpack_pairs(words: jax.Array) -> jax.Array:
    """int32 [g, blocks / 2, n] -> f32 [g, blocks, n]."""
    w = jax.lax.bitcast_convert_type(words, jnp.uint32)
    lo = jax.lax.bitcast_convert_type((w & jnp.uint32(0xFFFF)).astype(jnp.uint16), BF16)
    hi = jax.lax.bitcast_convert_type((w >> 16).astype(jnp.uint16), BF16)
    g, half, n = words.shape
    return jnp.stack([lo, hi], axis=2).reshape(g, 2 * half, n).astype(F32)


def _e2m1(code: jax.Array) -> jax.Array:
    """4-bit float4_e2m1fn code (sign, 2 exponent bits, 1 mantissa bit) -> f32 value."""
    sign = 1.0 - 2.0 * (code >> 3).astype(F32)
    e = (code >> 1) & 3
    m = (code & 1).astype(F32)
    pow2 = jnp.where(e == 1, 1.0, jnp.where(e == 2, 2.0, 4.0))
    mag = jnp.where(e == 0, 0.5 * m, (1.0 + 0.5 * m) * pow2)
    return sign * mag


def _decode_fp4(packed: jax.Array, low_first: bool) -> jax.Array:
    """uint8 [g, k / 2, n] -> f32 e2m1 values [g, k, n]; low_first: low nibble is the even k."""
    b = packed.astype(jnp.int32)
    lo, hi = _e2m1(b & 15), _e2m1(b >> 4)
    first, second = (lo, hi) if low_first else (hi, lo)
    g, half, n = packed.shape
    return jnp.stack([first, second], axis=2).reshape(g, 2 * half, n)


def _rms_rel(a: jax.Array, b: jax.Array) -> jax.Array:
    a, b = a.astype(F32), b.astype(F32)
    return jnp.sqrt(jnp.sum((a - b) ** 2) / jnp.maximum(jnp.sum(b * b), 1e-30))


def _worst_row(a: jax.Array, b: jax.Array) -> jax.Array:
    a, b = a.astype(F32), b.astype(F32)
    scale = jnp.maximum(jnp.max(jnp.abs(b), axis=1), 1e-30)
    return jnp.max(jnp.max(jnp.abs(a - b), axis=1) / scale)


class MusePrefillGmmE4m3(JaxBenchCase):
    MODEL: ClassVar[object] = "muse-spark-pp8-prefill-gmm-v2-e4m3"
    BUCKET: ClassVar[type[GmmE4m3Bucket]] = GmmE4m3Bucket
    DONATE_INPUTS: ClassVar[bool] = False
    GRID: ClassVar[dict[str, list[Any]]] = {
        "mode": [0, 3, 4],
        "call": [1, 2],
        "tn": [2048, 1024],
        "experts": [256, 16],
        "tokens": [4096],
        "skew": [0, 5],
        "llo": ["all"],
        "xprof": ["all"],
    }

    def mesh(self, devices: Sequence[jax.Device]) -> jax.sharding.Mesh:
        # A PP8 stage holds all 256 experts on one core (ep=1).
        return jax.sharding.Mesh(np.asarray(sorted(devices, key=lambda d: d.id)[:1]), ("x",))

    def bucket(self, shape: GmmE4m3Bucket) -> GmmE4m3Bucket:
        if shape.mode not in MODE_NAMES:
            raise Unsupported(f"mode={shape.mode}: valid {sorted(MODE_NAMES)}")
        if shape.call not in (1, 2):
            raise Unsupported(f"call={shape.call}: 1=gmm1_silu, 2=gmm2")
        if shape.tn not in (1024, 2048):
            raise Unsupported(f"tn={shape.tn}: 1024 or 2048")
        if shape.experts not in (EXPERTS_FULL, EXPERTS_ACC):
            raise Unsupported(f"experts={shape.experts}: {EXPERTS_FULL} (timing) or {EXPERTS_ACC} (accuracy)")
        if shape.mode == 0 and (shape.tn != 2048 or shape.experts != EXPERTS_FULL):
            raise Unsupported("mode 0 is the serving baseline: tn 2048, 256 experts only")
        if shape.tokens <= 0 or shape.tokens % 128 != 0:
            raise Unsupported(f"tokens={shape.tokens}: must be a positive multiple of 128")
        return GmmE4m3Bucket(
            mode=shape.mode, call=shape.call, tn=shape.tn, experts=shape.experts, tokens=shape.tokens, skew=0
        )

    def warm(self) -> None:
        pass

    @staticmethod
    def _dims(b: GmmE4m3Bucket) -> tuple[int, int]:
        m = b.tokens * TOPK * b.experts // EXPERTS_FULL
        n_out = 2 * INTER if b.call == 1 else HE
        return m, n_out

    def input_specs(self, mesh: jax.sharding.Mesh, bucket: GmmE4m3Bucket) -> Any:
        rep = NamedSharding(mesh, P())
        m, n_out = self._dims(bucket)
        e = bucket.experts
        pairs = (e, HE // (GROUP * 2), n_out)
        return {
            "lhs": jax.ShapeDtypeStruct((m, HE), BF16, sharding=rep),
            "group_sizes": jax.ShapeDtypeStruct((e,), jnp.int32, sharding=rep),
            "rhs": jax.ShapeDtypeStruct((e, HE // 2, n_out), jnp.uint8, sharding=rep),
            # bf16-pair group-16 scales: serving (s_norm x cs) and normalized (s_norm).
            "scale_srv": jax.ShapeDtypeStruct(pairs, jnp.int32, sharding=rep),
            "scale_norm": jax.ShapeDtypeStruct(pairs, jnp.int32, sharding=rep),
            "cs": jax.ShapeDtypeStruct((e, 1, n_out), F32, sharding=rep),
        }

    def init_inputs(
        self,
        mesh: jax.sharding.Mesh,
        bucket: GmmE4m3Bucket,
        run_params: Mapping[str, jax.Array],
    ) -> Any:
        skew_x10 = run_params["skew"]
        m, n_out = self._dims(bucket)
        e = bucket.experts
        reps = e // SEED_E

        # Routing: uniform when skew == 0 (always for the accuracy bucket), Gumbel top-8 otherwise.
        unif_gs = jnp.full((e,), m // e, dtype=jnp.int32)
        if e == EXPERTS_FULL:
            sigma = skew_x10.astype(F32) * 0.1
            u1 = _uniform01((e,), 31)
            u2 = _uniform01((e,), 32)
            pop_logits = sigma * jnp.sqrt(-2.0 * jnp.log(u1)) * jnp.cos(2.0 * jnp.pi * u2)
            gumbel_u = _uniform01((bucket.tokens, e), 33)
            scores = pop_logits[None, :] - jnp.log(-jnp.log(gumbel_u))
            _, top_ids = jax.lax.top_k(scores, TOPK)
            skew_gs = jnp.bincount(top_ids.reshape(-1), length=e).astype(jnp.int32)
            group_sizes = jnp.where(skew_x10 == 0, unif_gs, skew_gs)
        else:
            group_sizes = unif_gs + jnp.zeros((e,), jnp.int32) * skew_x10.astype(jnp.int32)

        lhs = (_unit((m, HE), 1) * 0.5).astype(BF16)
        seed_w = (_hash((SEED_E, HE // 2, n_out), 2) & jnp.uint32(0xFF)).astype(jnp.uint8)
        blocks = HE // GROUP
        # s_norm in [1.28, 2.56): code x s_norm stays well inside e4m3's range (max 448).
        s_norm = (1.28 * (1.0 + _uniform01((SEED_E, blocks // 2, n_out, 2), 3))).astype(BF16)
        s_srv = (s_norm.astype(F32) * CS).astype(BF16)  # exact: cs is a power of two
        return {
            "lhs": lhs,
            "group_sizes": group_sizes,
            "rhs": jnp.tile(seed_w, (reps, 1, 1)),
            "scale_srv": jnp.tile(_pack_pairs(s_srv), (reps, 1, 1)),
            "scale_norm": jnp.tile(_pack_pairs(s_norm), (reps, 1, 1)),
            "cs": jnp.full((e, 1, n_out), CS, F32),
        }

    def _kernel(self, inputs: Any, bucket: GmmE4m3Bucket, mode: int) -> jax.Array:
        from sglang_tpu.moe.pallas import gmm_v2 as G

        # Mode 0 keeps the serving tile_n even when the variant under test runs 1024.
        tn = 2048 if mode == 0 else bucket.tn
        tiles = G.TileSizes(tile_m=TILE_M, tile_k=HE, tile_n=tn)
        common = dict(
            lhs=inputs["lhs"],
            rhs=inputs["rhs"],
            group_sizes=inputs["group_sizes"],
            zero_initialize=True,
            preferred_element_type=BF16,
            tile_info=tiles,
            fuse_act="silu" if bucket.call == 1 else None,
            packed_fp4=True,
            maybe_quantize_lhs=True,
        )
        if mode == 0:
            return G.gmm_v2(rhs_scale=inputs["scale_srv"], **common)
        return G.gmm_v2(
            rhs_scale=inputs["scale_norm"],
            rhs_channel_scale=inputs["cs"],
            lhs_quant_block=LHS_QBLOCK[mode],
            **common,
        )

    def _f32_reference(self, inputs: Any, bucket: GmmE4m3Bucket, low_first: bool) -> jax.Array:
        e = bucket.experts
        m, _ = self._dims(bucket)
        w = _decode_fp4(inputs["rhs"], low_first)  # [e, K, n]
        s = jnp.repeat(_unpack_pairs(inputs["scale_srv"]), GROUP, axis=1)  # [e, K, n]
        x = inputs["lhs"].astype(F32).reshape(e, m // e, HE)
        y = jnp.einsum("gmk,gkn->gmn", x, w * s, preferred_element_type=F32)
        if bucket.call == 1:
            y = jax.nn.silu(y[..., :INTER]) * y[..., INTER:]
        return y.reshape(m, -1)

    def forward(self, weights: Any, inputs: Any, bucket: GmmE4m3Bucket) -> Any:
        y = self._kernel(inputs, bucket, bucket.mode)
        if bucket.experts == EXPERTS_FULL:
            return y
        y_srv = self._kernel(inputs, bucket, 0)
        ref_a = self._f32_reference(inputs, bucket, True)
        ref_b = self._f32_reference(inputs, bucket, False)
        metrics = (
            _rms_rel(y_srv, ref_a),
            _rms_rel(y_srv, ref_b),
            _rms_rel(y, ref_a),
            _rms_rel(y, ref_b),
            _rms_rel(y, y_srv),
            _worst_row(y, y_srv),
        )
        return tuple((1.0 + v).reshape(1, 1).astype(F32) for v in metrics)

    def reference_forward(self, weights: Any, inputs: Any, bucket: GmmE4m3Bucket) -> Any:
        if bucket.experts == EXPERTS_FULL:
            return self._kernel(inputs, bucket, 0)
        return tuple(jnp.ones((1, 1), F32) for _ in range(6))

    def describe(self, b: GmmE4m3Bucket) -> str:
        kind = "timing" if b.experts == EXPERTS_FULL else "accuracy-metrics"
        call_name = "gmm1_silu" if b.call == 1 else "gmm2"
        return f"pp8_gmm_e4m3 {MODE_NAMES[b.mode]} {call_name} {kind} tiles=({TILE_M},{HE},{b.tn})"
