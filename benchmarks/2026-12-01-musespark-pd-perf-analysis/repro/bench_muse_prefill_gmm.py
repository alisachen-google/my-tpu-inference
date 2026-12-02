# SPDX-License-Identifier: Apache-2.0
"""Call time of the Muse Spark PP prefill's expert grouped matmuls (gmm_v2), without a server.

One layer of the stock Pallas gmm_v2 path as a PP8 stage runs it (ep 1: all 256 NVFP4 experts on
the device, group-16 block scales stored as int32 bf16 pairs, bf16 activations = W4A16 with the
weights dequantized in VMEM): for a chunk of T tokens, top-8 routing gives 8 * T expert-sorted
rows, and the layer runs

    gmm1: [8T, 4096] x w13 [256, 4096, 8192] with the gated SiLU fused  -> [8T, 4096]
    gmm2: [8T, 4096] x w2  [256, 4096, 4096]                            -> [8T, 4096]

Serving names at T = 4096: `gmm_v2-g_256-m_32768-k_4096-act_silu-n_4096-tm_192-...` (4.7 ms) and
`...-act_None-n_4096-tm_192-...` (2.5 ms). Random weights and activations at the real shapes; the
row split over experts comes from --routing (uniform, or top-8 of a skewed expert popularity).
Tiles come from the same lookup the serving bridge uses (fused_moe_op._lookup_tile_info) unless
GMM_BENCH_TILES=tm,tk,tn is set; kernel variants are switched by env (see gmm_v2.py).

    eval $(python3 -m torch.tpu.distributed)
    export TORCH_TPU_TOPOLOGY TORCH_TPU_SLICEBUILDER_ADDRESSES WORLD_SIZE
    torchrun --nproc_per_node="$WORLD_SIZE" test/manual/tpu/bench_muse_prefill_gmm.py \
        --tokens 4096 --routing uniform skew0.5 skew1.0 --steps 12

Every process runs the same calls on its own device at the same time (as the eight stages of the
pipeline do) and prints one `GMM_BENCH {...}` line per (tokens, routing, call). A sample is
--reps back-to-back calls ended by one scalar read; ms is that wall time / reps, so it carries
the host dispatch of one op (reported as dispatch_ms from a trivial op for reference).
One variant per job: a second run in the same container can reuse the compile cache.
"""

import argparse
import json
import os
import statistics
import sys
import time
from typing import Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

EXPERTS, TOPK, HE, INTER, GROUP = 256, 8, 4096, 4096, 16
_SEED_E = 16  # random weights for this many experts, repeated over the 256
_NAMES: list = []


def _build_op():
    """A torch op around one gmm_v2 call, built the way fused_moe_op builds the serving op."""
    import jax
    from torch_tpu._internal.pallas import jax_op

    def _gmm_bench(
        lhs: jax.Array,  # [m, k] bf16, expert-sorted rows
        rhs: jax.Array,  # [g, k / 2, n or 2n] uint8 packed fp4
        rhs_scale: jax.Array,  # [g, k / 32, n or 2n] int32 bf16 pairs (or rank-4 f32)
        group_sizes: jax.Array,  # int32[g]
        fuse: int = 0,
        tm: int = 0,
        tk: int = 0,
        tn: int = 0,
        tag: str = "",  # only keys the trace cache
    ) -> jax.Array:
        from sglang_tpu.moe.pallas import fused_moe_op as bridge
        from sglang_tpu.moe.pallas import gmm_v2 as G

        g = rhs.shape[0]
        if tm:
            tile = G.TileSizes(tile_m=tm, tile_k=tk, tile_n=tn)
        elif fuse:
            tile = bridge._lookup_tile_info(
                lhs, rhs, rhs_scale, g, packed_fp4=True, gmm_v2_only=True
            )
        else:
            tile = bridge._gmm2_tile_source(lhs, rhs, rhs_scale, g, w2_packed=True)
        tiling = bridge._dividing_tile_k(
            bridge._vmem_safe_packed_tile_n(tile or G.calculate_tiling)
        )
        return G.gmm_v2(
            lhs=lhs,
            rhs=rhs,
            group_sizes=group_sizes,
            rhs_scale=rhs_scale,
            zero_initialize=True,  # the serving call (no_combine gathers every row back)
            preferred_element_type=lhs.dtype,
            tile_info=tiling,
            fuse_act="silu" if fuse else None,
            packed_fp4=True,
            maybe_quantize_lhs=True,
        )

    op = jax_op("sglang_tpu_bench::muse_prefill_gmm", _gmm_bench)

    def _fake(
        lhs: torch.Tensor,
        rhs: torch.Tensor,
        rhs_scale: torch.Tensor,
        group_sizes: torch.Tensor,
        fuse: int = 0,
        tm: int = 0,
        tk: int = 0,
        tn: int = 0,
        tag: str = "",
    ):
        n = rhs.shape[2] // 2 if fuse else rhs.shape[2]
        return lhs.new_empty((lhs.shape[0], n))

    op.register_fake(_fake)
    return op


def _pair_scales(e: int, blocks: int, n: int, g: torch.Generator) -> torch.Tensor:
    """[e, blocks / 2, n] int32: word j = bf16 scales of K blocks 2j (low) and 2j + 1 (high)."""
    s = (0.01 * (1.0 + torch.rand(e, blocks // 2, n, 2, generator=g))).to(torch.bfloat16)
    return s.contiguous().view(torch.int32).reshape(e, blocks // 2, n).clone()


def _f32_scales(e: int, blocks: int, n: int, g: torch.Generator) -> torch.Tensor:
    """[e, blocks, 1, n] f32 (gmm_v2's rank-4 layout)."""
    return (0.01 * (1.0 + torch.rand(e, blocks, 1, n, generator=g))).float()


def _weights(n: int, g: torch.Generator, device, scale_kind: str):
    w = torch.randint(0, 256, (_SEED_E, HE // 2, n), generator=g, dtype=torch.uint8).to(device)
    w = w.repeat(EXPERTS // _SEED_E, 1, 1).contiguous()
    blocks = HE // GROUP
    if scale_kind == "f32":
        s = _f32_scales(_SEED_E, blocks, n, g).to(device).repeat(EXPERTS // _SEED_E, 1, 1, 1)
    else:
        s = _pair_scales(_SEED_E, blocks, n, g).to(device).repeat(EXPERTS // _SEED_E, 1, 1)
    return w, s.contiguous()


def _group_sizes(tokens: int, routing: str, g: torch.Generator) -> torch.Tensor:
    """Rows per expert for one chunk: uniform, or top-8 per token of a skewed popularity."""
    if routing == "uniform":
        return torch.full((EXPERTS,), tokens * TOPK // EXPERTS, dtype=torch.int32)
    sigma = float(routing.replace("skew", "") or 0.5)
    logits = sigma * torch.randn(EXPERTS, generator=g)
    u = torch.rand(tokens, EXPERTS, generator=g).clamp_(1e-9, 1 - 1e-9)
    ids = (logits[None, :] - torch.log(-torch.log(u))).topk(TOPK, dim=1).indices
    return torch.bincount(ids.reshape(-1), minlength=EXPERTS).to(torch.int32)


def _time(fn, reps: int, steps: int, warmup: int):
    times = []
    for _ in range(warmup + steps):
        dist.barrier()
        t0 = time.perf_counter()
        out = None
        for _ in range(reps):
            out = fn()
        float(out.reshape(-1)[0].float().item())  # one scalar back: the queue has drained
        times.append((time.perf_counter() - t0) / reps)
    t = sorted(times[warmup:])
    return {
        "ms_median": round(statistics.median(t) * 1e3, 3),
        "ms_min": round(t[0] * 1e3, 3),
        "ms_p90": round(t[max(0, int(len(t) * 0.9) - 1)] * 1e3, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", nargs="+", type=int, default=[4096])
    ap.add_argument("--routing", nargs="+", default=["uniform", "skew0.5", "skew1.0"])
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--scales", default="pairs", choices=["pairs", "f32"])
    ap.add_argument("--xprof-dir", default="")
    args = ap.parse_args()

    dist.init_process_group(backend="tpu_dist")
    rank = dist.get_rank()
    torch.set_num_threads(max(1, (os.cpu_count() or 8) // max(1, dist.get_world_size())))
    device = torch.device("tpu")

    from sglang_tpu.moe.pallas import gmm_v2 as G

    orig_name = G.get_scope_name

    def _name(cfgs):
        n = orig_name(cfgs)
        _NAMES.append(n)
        return n

    G.get_scope_name = _name
    op = _build_op()
    tiles = [int(x) for x in os.environ.get("GMM_BENCH_TILES", "0,0,0").split(",")]
    tiles2 = [int(x) for x in os.environ.get("GMM_BENCH_TILES2", "").split(",") if x] or tiles
    variant = {k: v for k, v in os.environ.items() if k.startswith("SGLANG_TPU_GMM_") or k.startswith("GMM_BENCH_")}
    tag = json.dumps(variant, sort_keys=True)

    g = torch.Generator().manual_seed(1234 + rank)
    w13, w13_s = _weights(2 * INTER, g, device, args.scales)
    w2, w2_s = _weights(HE, g, device, args.scales)
    one = torch.ones(8, device=device)
    for _ in range(3):
        float((one + 1)[0].item())
    t0 = time.perf_counter()
    for _ in range(50):
        float((one + 1)[0].item())
    dispatch_ms = round((time.perf_counter() - t0) / 50 * 1e3, 3)
    if rank == 0:
        print(
            f"GMM_BENCH_SETUP world={dist.get_world_size()} scales={args.scales} tiles={tiles} "
            f"tiles2={tiles2} variant={tag} dispatch_ms={dispatch_ms}",
            flush=True,
        )

    for tokens in args.tokens:
        m = tokens * TOPK
        x = (0.5 * torch.randn(m, HE, generator=g)).to(torch.bfloat16).to(device)
        h = (0.5 * torch.randn(m, INTER, generator=g)).to(torch.bfloat16).to(device)
        for routing in args.routing:
            gs_cpu = _group_sizes(tokens, routing, g)
            gs = gs_cpu.to(device)
            calls = (
                ("gmm1", lambda: op(x, w13, w13_s, gs, 1, *tiles, tag)),
                ("gmm2", lambda: op(h, w2, w2_s, gs, 0, *tiles2, tag)),
            )
            for name, fn in calls:
                dist.barrier()
                _NAMES.clear()
                try:
                    t_first = time.perf_counter()
                    float(fn().reshape(-1)[0].float().item())
                    t_first = time.perf_counter() - t_first
                    res = _time(fn, args.reps, args.steps, args.warmup)
                except Exception as exc:
                    print(
                        "GMM_BENCH_FAIL "
                        + json.dumps({"rank": rank, "tokens": tokens, "call": name, "error": repr(exc)[:600]}),
                        flush=True,
                    )
                    raise
                if args.xprof_dir and rank == 0:
                    from pathlib import Path

                    from sglang_tpu.profiler import start_tpu_profile, stop_tpu_profile

                    trace = start_tpu_profile(
                        output_dir=Path(args.xprof_dir) / f"t{tokens}-{routing}-{name}", with_cpu=False
                    )
                    for _ in range(3):
                        float(fn().reshape(-1)[0].float().item())
                    stop_tpu_profile(trace)
                n_out = 2 * INTER if name == "gmm1" else HE
                flops = 2 * m * HE * n_out
                res.update(
                    {
                        "rank": rank,
                        "tokens": tokens,
                        "routing": routing,
                        "call": name,
                        "kernels": sorted(set(_NAMES)),
                        "rows_max": int(gs_cpu.max()),
                        "rows_p90": int(gs_cpu.float().quantile(0.9)),
                        "experts_hit": int((gs_cpu > 0).sum()),
                        "pflop_per_s": round(flops / (res["ms_median"] * 1e-3) / 1e15, 3),
                        "first_call_s": round(t_first, 1),
                        "dispatch_ms": dispatch_ms,
                        "variant": variant,
                    }
                )
                print("GMM_BENCH " + json.dumps(res), flush=True)
    print(f"GMM_BENCH_DONE rank={rank}", flush=True)


if __name__ == "__main__":
    main()
