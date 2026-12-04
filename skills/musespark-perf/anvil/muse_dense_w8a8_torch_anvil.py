"""Muse Spark PP8 prefill dense projections on the serving (torch_tpu) path: bf16 as served vs
fp8 W8A8.

The JAX probe (muse_prefill_dense_anvil.py) showed the fp8 x fp8 dot
at 1.7x to 1.8x the bf16 x bf16 one at 4096 rows. Serving runs these projections through sglang's
linear layers on torch_tpu, so this case times the same two paths there:

mode (compile):
  0: F.linear(x, w) with the bf16 weight (what the PP8 prefill runs today)
  1: sglang_tpu.fp8_linear.apply_tpu_fp8_linear (the tree's W8A8 path: per-row e4m3 activations,
     torch._scaled_mm against the e4m3 K-major weight, f32 accumulation)
  2: the same math written inline (no sglang import), in case mode 1 does not import
proj (compile): 0 = qkv 8192 -> 10240, 1 = gate / o 8192 -> 8192, 3 = pre_expert 8192 -> 4096,
  4 = post_expert 4096 -> 8192
metric (compile): 0 = timing; the reference is the f32 product with the bf16 weight, so the
  reported error is the worst row against exact math. 1 = accuracy: the program returns
  1 + rms error and 1 + worst-row error of this mode against mode 0 computed in the same graph,
  the reference returns ones, so the reported errors are the metrics.

Every rank (TPU core) runs its own copy, as the 8 PP stages do. Weights are random; the fp8
weight is quantized per output column on the host, as fp8_weight_linear.quantize_k_major does.

Result (../references/detours.md, item D2): W8A8 is 1.59x to 1.84x faster, rms error 3.8%.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from anvil.agent_sdk.lib import Bucket, TorchBenchCase, TorchContext, Unsupported, bucket_param

SOURCE = {
    "repo": "alisachen-google/sglang-torchtpu",
    "branch": "musespark-pd-prefill-wb",
    "commit": "eb2d5df71c9760d89d085c34628fada3caf8955a",
}
TOPOLOGY = "2x2x1"

SHAPES = {0: (8192, 10240), 1: (8192, 8192), 3: (8192, 4096), 4: (4096, 8192)}  # proj -> (K, N)
FP8_MAX = 448.0


@dataclass(frozen=True, order=True)
class DenseTorchBucket(Bucket):
    mode: int = bucket_param("0=bf16 F.linear (served), 1=tree W8A8 (apply_tpu_fp8_linear), 2=inline W8A8")
    proj: int = bucket_param("0=qkv, 1=gate/o, 3=pre_expert, 4=post_expert")
    metric: int = bucket_param("0=timing, 1=accuracy metrics against bf16")
    rows: int = bucket_param("chunk tokens (4096)")


class MuseDenseW8A8Torch(TorchBenchCase[DenseTorchBucket]):
    MODEL = "muse-spark-pp8-dense-w8a8-torch"
    BUCKET = DenseTorchBucket
    RANKS = 8  # a tpu7x host's TPU cores: 8 PP stages, each with its own copy
    GRID: ClassVar[dict[str, list[object]]] = {
        "mode": [0, 1, 2],
        "proj": [0, 1, 3, 4],
        "metric": [0, 1],
        "rows": [4096],
    }

    def bucket(self, shape: DenseTorchBucket) -> DenseTorchBucket:
        if shape.mode not in (0, 1, 2) or shape.proj not in SHAPES or shape.metric not in (0, 1):
            raise Unsupported(f"mode={shape.mode} proj={shape.proj} metric={shape.metric}")
        if shape.metric == 1 and shape.mode == 0:
            raise Unsupported("mode 0 is the reference of the accuracy bucket")
        if shape.rows <= 0 or shape.rows % 16:
            raise Unsupported(f"rows={shape.rows}: a positive multiple of 16")
        return shape.compile_bucket()

    def setup(self, ctx: TorchContext, shape: DenseTorchBucket) -> None:
        import torch
        import torch.nn.functional as F

        k, n = SHAPES[shape.proj]
        gen = torch.Generator().manual_seed(1000 * shape.proj + ctx.rank.rank)
        x = torch.randn(shape.rows, k, generator=gen, dtype=torch.float32).to(torch.bfloat16)
        w = (torch.randn(n, k, generator=gen, dtype=torch.float32) / k**0.5).to(torch.bfloat16)
        # Host-side fp8 copy: K-major [K, N], one scale per output column.
        wk = w.t().contiguous().float()
        w_scale = (wk.abs().amax(dim=0) / FP8_MAX).clamp_min(1e-12)
        w8k = (wk / w_scale).to(torch.float8_e4m3fn)
        one = torch.ones(1, dtype=torch.float32)
        self.host = (x, w)

        def bf16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return F.linear(x, w)

        def w8a8_inline(x: torch.Tensor, w8k: torch.Tensor, w_scale: torch.Tensor, one: torch.Tensor) -> torch.Tensor:
            x_scale = torch.clamp(x.abs().amax(dim=1, keepdim=True).float() / FP8_MAX, min=1e-12)
            x_q = (x.float() / x_scale).to(torch.float8_e4m3fn)
            out = torch._scaled_mm(x_q, w8k, scale_a=one, scale_b=one, out_dtype=torch.float32)
            return (out * x_scale * w_scale.reshape(1, -1)).to(x.dtype)

        if shape.mode == 1:
            from sglang_tpu.fp8_linear import apply_tpu_fp8_linear

            def w8a8(x: torch.Tensor, w8k: torch.Tensor, w_scale: torch.Tensor, one: torch.Tensor) -> torch.Tensor:
                del one
                return apply_tpu_fp8_linear(x, w8k, w_scale)
        else:
            w8a8 = w8a8_inline

        def metrics(x: torch.Tensor, w: torch.Tensor, w8k: torch.Tensor, w_scale: torch.Tensor, one: torch.Tensor):
            y = w8a8(x, w8k, w_scale, one).float()
            ref = F.linear(x, w).float()
            rms = torch.sqrt(((y - ref) ** 2).sum() / (ref**2).sum().clamp_min(1e-30))
            row_scale = ref.abs().amax(dim=1).clamp_min(1e-30)
            worst = ((y - ref).abs().amax(dim=1) / row_scale).amax()
            return (1.0 + rms).reshape(1, 1), (1.0 + worst).reshape(1, 1)

        if shape.metric == 1:
            fn, args = metrics, (x, w, w8k, w_scale, one)
        elif shape.mode == 0:
            fn, args = bf16, (x, w)
        else:
            fn, args = w8a8, (x, w8k, w_scale, one)
        self.args = [t.to("tpu") for t in args]
        self.fn = torch.compile(fn, backend="tpu", fullgraph=True, dynamic=False)
        with ctx.program():  # the bucket's one program
            self.fn(*self.args)
            self.sync()

    def run(self, ctx: TorchContext, shape: DenseTorchBucket) -> object:
        return self.fn(*self.args)

    def reference(self, ctx: TorchContext, shape: DenseTorchBucket) -> object:
        import torch

        if shape.metric == 1:
            return torch.ones(1, 1), torch.ones(1, 1)
        x, w = self.host
        return x.float() @ w.float().t()

    def describe(self, b: DenseTorchBucket) -> str:
        mode = {0: "bf16 F.linear", 1: "W8A8 tree fn", 2: "W8A8 inline"}[b.mode]
        proj = {0: "qkv", 1: "gate/o", 3: "pre_expert", 4: "post_expert"}.get(b.proj, "?")
        return f"pp8_dense_torch {proj} {mode} {'timing' if b.metric == 0 else 'accuracy-metrics'} rows={b.rows}"
