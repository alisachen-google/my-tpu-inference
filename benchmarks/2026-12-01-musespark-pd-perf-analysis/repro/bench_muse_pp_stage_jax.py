# SPDX-License-Identifier: Apache-2.0
"""Step time of the JAX PP prefill stage (prefill/pp/stage.py) at AgentX shapes, no server.

One 8-layer stage per device, all eight at once, random weights in the serving layouts
(builders of bench_muse_pp_stage.py). A case is <rows>x<requests>@<cached tokens per request>:
one chunk of <rows> new tokens shared evenly by the requests, each after its cached prefix.
Prints one PPJ_BENCH line per rank and case: ms per stage step, synchronized."""
import argparse, json, os, statistics, sys, time, traceback
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_muse_pp_stage as B


def build(rows, n_layers, global_layers):
    import jax
    from torch_tpu._internal.pallas import pallas as pallas_impl
    from sglang_tpu.megakernels.muse_megakernel.prefill.pp.stage import (
        N_DENSE_WEIGHTS, N_STEP_ARGS, build_stage)
    from sglang_tpu.pallas_jax_op import _CpuExportJaxCallable

    body = build_stage(tuple(range(n_layers)), ("fp4",) * n_layers, global_layers)
    n_args = N_STEP_ARGS + N_DENSE_WEIGHTS + 5 * n_layers
    kv0 = n_args - n_layers

    def fn(*xs):
        return tuple(body(*xs))

    donate = tuple(range(kv0, n_args))
    c = _CpuExportJaxCallable(
        name=f"jax_ppj_r{rows}", jit_fn=jax.jit(fn, donate_argnums=donate, keep_unused=True),
        trace_key=pallas_impl._get_kernel_invocation_key(f"ppj_{rows}_{id(fn)}", [], {"donate": donate}),
        mesh=None, input_partition_specs=None, static_argnums=(), donate_argnums=donate,
        input_output_aliases={kv0 + i: 1 + i for i in range(n_layers)})
    c.sglang_output_shardings = ()
    return c


def register(name, call):
    @torch.library.custom_op(f"ppj::{name}", mutates_args=("kv",), device_types=["tpu"])
    def op(pos: torch.Tensor, kv_lens: torch.Tensor, cu_q: torch.Tensor, d: torch.Tensor,
           pf: torch.Tensor, psw: torch.Tensor, x: torch.Tensor, weights: list[torch.Tensor],
           experts: list[torch.Tensor], kv: list[torch.Tensor]) -> torch.Tensor:
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        with tpu_info_for_cpu_export():
            return call(pos, kv_lens, cu_q, d, pf, psw, x, *weights, *experts, *kv)[0]

    @op.register_fake
    def _(pos, kv_lens, cu_q, d, pf, psw, x, weights, experts, kv):
        return x.new_empty(x.shape)

    fn = getattr(torch.ops.ppj, name)
    return torch.compile(lambda *a: fn(*a), fullgraph=True, dynamic=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--global-layers", default="1,5")
    ap.add_argument("--steps", type=int, default=12)
    a = ap.parse_args()
    dist.init_process_group(backend="tpu_dist")
    rank = dist.get_rank()
    torch._dynamo.config.cache_size_limit = 256
    dev = torch.device("tpu")
    gl = tuple(int(x) for x in a.global_layers.split(","))
    cases = []
    for s in a.cases:
        shape, ctx = s.split("@"); rows, n = (int(v) for v in shape.split("x"))
        cases.append((s, rows, n, int(ctx)))
    try:
        P = B.PAGE
        pages = max(n * -(-(ctx + rows // n) // P) for _, rows, n, ctx in cases)
        swa = max(n * (-(-(B.WINDOW + rows // n) // P) + 1) for _, rows, n, _ in cases)
        maxpos = max(ctx + rows for _, rows, _, ctx in cases) + 8
        w = B.build_weights(a.layers, -(-maxpos // 8) * 8, rank, dev)
        weights = [w[0]] + w[2:]  # no final norm in the stage program
        # the stage reads fp4 block scales as [E, K / 256, N]
        experts = [t.squeeze(2) if t.dim() == 4 else t for t in B.build_experts(a.layers, rank, dev, True)]
        kv = B.build_pools(a.layers, gl, pages, swa, rank, dev)
        fns = {}
        for i, (name, rows, n, ctx) in enumerate(cases):
            per = rows // n
            pps = -(-(ctx + per) // P)
            pf = torch.arange(1, n * pps + 1, dtype=torch.int32)
            sp = -(-(B.WINDOW + per) // P) + 1
            psw = torch.cat([(torch.arange(pps) % sp) + 1 + j * sp for j in range(n)]).to(torch.int32)
            step = [torch.cat([torch.arange(ctx, ctx + per) for _ in range(n)]).to(torch.int32),
                    torch.full((n,), ctx + per, dtype=torch.int32),
                    (torch.arange(n + 1) * per).to(torch.int32),
                    torch.tensor([n, n, n], dtype=torch.int32), pf, psw,
                    torch.randn(rows, B.HIDDEN, generator=B._gen(rank, "x", i)).float()]
            step = [t.to(dev) for t in step]
            key = f"c{i}"
            fns[key] = register(key, build(rows, a.layers, gl))
            t = []
            for k in range(3 + a.steps):
                dist.barrier(); t0 = time.perf_counter()
                out = fns[key](*step, weights, experts, kv)
                torch.accelerator.synchronize(); t.append(time.perf_counter() - t0)
            m = statistics.median(t[3:])
            print("PPJ_BENCH " + json.dumps({"case": name, "rank": rank, "ms": round(m * 1e3, 2),
                  "ms_min": round(min(t[3:]) * 1e3, 2), "first_s": round(t[0], 1),
                  "host_tok_s": round(rows / m), "finite": bool(torch.isfinite(out).all().item())}), flush=True)
    except Exception as e:
        print("PPJ_FAIL " + json.dumps({"rank": rank, "error": repr(e)[:900], "tb": traceback.format_exc()[-1800:].replace("\n", " | ")}), flush=True)
        raise
    print(f"PPJ_DONE rank={rank}", flush=True)


if __name__ == "__main__":
    main()
