"""Muse Spark PP8 prefill dense matmul probe: bf16 activations (as served) vs e4m3 activations.

One dense projection of a 4096-token chunk on one core, plain XLA ops (no Pallas):
  proj=0: qkvg  [4096, 8192] x [8192, 18432]
  proj=1: o     [4096, 8192] x [8192, 8192]

mode (compile):
  0: bf16 x bf16, weights stored as bf16: what the PP8 prefill serves
  2: bf16 activations x e4m3 weights converted to bf16 in the graph (the megakernel's mixed
     path; PP8 does not serve it, so it is not the baseline)
  1: e4m3 x e4m3: each activation row scaled to e4m3 (row abs-max / 448), f32 accumulate,
     then row scale x channel scale
All modes use the same logical weights w_q x cs (e4m3 codes times a power-of-two channel scale),
so mode 1 differs from mode 0 only by the activation rounding.

metric (compile): 0 = timing bucket (reference = mode 0, so ref error is the worst row against
bf16 x bf16). 1 = accuracy bucket: forward returns 1 + rms error and 1 + worst-row error of this
mode against mode 0, the reference returns ones, so the reported errors are the metrics.

Result (../references/detours.md, item D2): mode 1 is 1.81x (qkvg) and 1.71x (o) faster than mode 0.
"""
from __future__ import annotations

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

HIDDEN = 8192
N_OUT = {0: 18432, 1: 8192}
PROJ_NAMES = {0: "qkvg", 1: "o"}
MODE_NAMES = {0: "bf16_x_bf16", 2: "bf16_x_e4m3_in_graph", 1: "e4m3_x_e4m3"}
CS = 2.0**-6
BF16 = jnp.bfloat16
F32 = jnp.float32
FP8 = jnp.float8_e4m3fn
FP8_MAX = 448.0


@dataclass(frozen=True, order=True)
class DenseBucket(Bucket):
    mode: int = bucket_param("0=bf16 x bf16, 2=bf16 x e4m3 converted in graph, 1=e4m3 x e4m3")
    proj: int = bucket_param("0=qkvg 8192->18432, 1=o 8192->8192")
    metric: int = bucket_param("0=timing, 1=accuracy metrics against mode 0")
    rows: int = bucket_param("chunk tokens (4096)")
    seed: int = run_param("input seed")


def _hash(shape: tuple[int, ...], salt: jax.Array | int) -> jax.Array:
    i = jnp.zeros(shape, jnp.uint32)
    for d in range(len(shape)):
        i = i * jnp.uint32(shape[d]) + jax.lax.broadcasted_iota(jnp.uint32, shape, d)
    x = i * jnp.uint32(2654435761) + jnp.asarray(salt, jnp.uint32) * jnp.uint32(40503) + jnp.uint32(1)
    x = x ^ (x >> 15)
    x = x * jnp.uint32(2246822519)
    return x ^ (x >> 13)


def _unit(shape: tuple[int, ...], salt: jax.Array | int) -> jax.Array:
    return (_hash(shape, salt) >> 8).astype(F32) / 2.0**23 - 1.0


def _dot(a: jax.Array, b: jax.Array) -> jax.Array:
    return jax.lax.dot_general(a, b, (((1,), (0,)), ((), ())), preferred_element_type=F32)


def _rms_rel(a: jax.Array, b: jax.Array) -> jax.Array:
    a, b = a.astype(F32), b.astype(F32)
    return jnp.sqrt(jnp.sum((a - b) ** 2) / jnp.maximum(jnp.sum(b * b), 1e-30))


def _worst_row(a: jax.Array, b: jax.Array) -> jax.Array:
    a, b = a.astype(F32), b.astype(F32)
    scale = jnp.maximum(jnp.max(jnp.abs(b), axis=1), 1e-30)
    return jnp.max(jnp.max(jnp.abs(a - b), axis=1) / scale)


class MusePrefillDense(JaxBenchCase):
    MODEL: ClassVar[object] = "muse-spark-pp8-prefill-dense-probe"
    BUCKET: ClassVar[type[DenseBucket]] = DenseBucket
    DONATE_INPUTS: ClassVar[bool] = False
    GRID: ClassVar[dict[str, list[Any]]] = {
        "mode": [0, 2, 1],
        "proj": [0, 1],
        "metric": [0, 1],
        "rows": [4096],
        "seed": [1],
        "llo": ["all"],
        "xprof": ["all"],
    }

    def mesh(self, devices: Sequence[jax.Device]) -> jax.sharding.Mesh:
        return jax.sharding.Mesh(np.asarray(sorted(devices, key=lambda d: d.id)[:1]), ("x",))

    def bucket(self, shape: DenseBucket) -> DenseBucket:
        if shape.mode not in MODE_NAMES:
            raise Unsupported(f"mode={shape.mode}: valid {sorted(MODE_NAMES)}")
        if shape.proj not in N_OUT:
            raise Unsupported(f"proj={shape.proj}: 0=qkvg, 1=o")
        if shape.metric not in (0, 1):
            raise Unsupported(f"metric={shape.metric}: 0 or 1")
        if shape.metric == 1 and shape.mode == 0:
            raise Unsupported("mode 0 is the reference of the accuracy bucket")
        if shape.rows <= 0 or shape.rows % 128 != 0:
            raise Unsupported(f"rows={shape.rows}: must be a positive multiple of 128")
        return DenseBucket(mode=shape.mode, proj=shape.proj, metric=shape.metric, rows=shape.rows, seed=0)

    def warm(self) -> None:
        pass

    def input_specs(self, mesh: jax.sharding.Mesh, bucket: DenseBucket) -> Any:
        rep = NamedSharding(mesh, P())
        n = N_OUT[bucket.proj]
        return {
            "x": jax.ShapeDtypeStruct((bucket.rows, HIDDEN), BF16, sharding=rep),
            "w_q": jax.ShapeDtypeStruct((HIDDEN, n), FP8, sharding=rep),
            "w_bf16": jax.ShapeDtypeStruct((HIDDEN, n), BF16, sharding=rep),
            "cs": jax.ShapeDtypeStruct((1, n), F32, sharding=rep),
        }

    def init_inputs(
        self,
        mesh: jax.sharding.Mesh,
        bucket: DenseBucket,
        run_params: Mapping[str, jax.Array],
    ) -> Any:
        seed = run_params["seed"]
        n = N_OUT[bucket.proj]
        x = (_unit((bucket.rows, HIDDEN), seed) * 0.5).astype(BF16)
        # e4m3 codes with magnitudes up to about 4; logical weight = code x 2^-6.
        w_q = (_unit((HIDDEN, n), seed + 7) * 4.0).astype(FP8)
        cs = jnp.full((1, n), CS, F32)
        w_bf16 = (w_q.astype(F32) * CS).astype(BF16)  # exact: 3 mantissa bits, power-of-two scale
        return {"x": x, "w_q": w_q, "w_bf16": w_bf16, "cs": cs}

    def _compute(self, inputs: Any, mode: int) -> jax.Array:
        x = inputs["x"]
        if mode == 0:
            return _dot(x, inputs["w_bf16"]).astype(BF16)
        if mode == 2:
            w = (inputs["w_q"].astype(BF16).astype(F32) * inputs["cs"]).astype(BF16)
            return _dot(x, w).astype(BF16)
        amax = jnp.max(jnp.abs(x), axis=1, keepdims=True).astype(F32)
        scale = amax / FP8_MAX
        inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
        xq = (x.astype(F32) * inv).astype(FP8)
        y = _dot(xq, inputs["w_q"]) * scale * inputs["cs"]
        return y.astype(BF16)

    def forward(self, weights: Any, inputs: Any, bucket: DenseBucket) -> Any:
        y = self._compute(inputs, bucket.mode)
        if bucket.metric == 0:
            return y
        ref = self._compute(inputs, 0)
        return (
            (1.0 + _rms_rel(y, ref)).reshape(1, 1).astype(F32),
            (1.0 + _worst_row(y, ref)).reshape(1, 1).astype(F32),
        )

    def reference_forward(self, weights: Any, inputs: Any, bucket: DenseBucket) -> Any:
        if bucket.metric == 0:
            return self._compute(inputs, 0)
        return (jnp.ones((1, 1), F32), jnp.ones((1, 1), F32))

    def describe(self, b: DenseBucket) -> str:
        kind = "timing" if b.metric == 0 else "accuracy-metrics"
        return f"pp8_dense {PROJ_NAMES[b.proj]} {MODE_NAMES[b.mode]} {kind} rows={b.rows}"
