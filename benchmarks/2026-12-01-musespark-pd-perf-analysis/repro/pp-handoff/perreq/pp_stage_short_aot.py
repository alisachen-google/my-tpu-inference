"""Ahead-of-time compile one or more PP layers on a TPU7x topology."""

import os
import sys
import time
import resource
from pathlib import Path

rows, count = map(int, sys.argv[1:])
which = os.environ.get("WHICH", "global")
os.environ.update(
    TPU_ACCELERATOR_TYPE="tpu7x-8",
    TPU_WORKER_HOSTNAMES="localhost",
    TPU_WORKER_ID="0",
    JAX_PLATFORMS="cpu",
)
args = (
    next(
        r
        for r in Path("benchmark/tpu/recipe/muse_decode_bench.env")
        .read_text()
        .splitlines()
        if r.startswith("LIBTPU_INIT_ARGS=")
    )
    .split("=", 1)[1]
    .strip('"')
)
os.environ["LIBTPU_INIT_ARGS"] = args + " --xla_tpu_use_enhanced_launch_barrier=true"
import jax  # noqa: E402
import jax.numpy as j  # noqa: E402
from jax.experimental import mesh_utils, topologies  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402
from sglang_tpu.megakernels.muse_megakernel.prefill.pp import stage as G, kernels as K  # noqa: E402

T = jax.ShapeDtypeStruct
U, F, E, B = j.int32, j.float32, j.float8_e4m3fn, j.bfloat16


def args_for(R, L, global_layers, kinds):
    h, d, nh, nkv = K.HIDDEN, K.HEAD_DIM, K.Q_HEADS, K.KV_HEADS
    he, ei, nex = K.EXPERT_HIDDEN, K.INTER, K.N_EXPERTS
    qkv = 2 * (nh + nkv) * d
    cap = 16
    page = 256
    pps = 1048576 // page
    shape = [T((size,), U) for size in (R, cap, cap + 1, 3, cap * pps, cap * pps)]
    shape += [
        T((R, h), F),
        T((1048576, 2 * d), F),
        T((L, K.SMALL_ROWS, max(h, qkv)), F),
    ]
    shape += [
        T((L, a, b), dt)
        for a, b, dt in [
            (h, qkv, E),
            (nh * d, h, E),
            (h, he, E),
            (h, nex, B),
            (he, h, E),
        ]
    ]
    for kind in kinds:
        assert kind in {"fp4", "fp8"}
        for k, n in [(he, ei * 2), (ei, he)]:
            if kind == "fp4":
                shape.extend([T((nex, k // 8, n), U), T((nex, k // 256, n), B)])
            else:
                shape.extend([T((nex, k // 4, n), U), T((nex, 2, 1, n), B)])
    for layer in range(L):
        pages = 4300 if layer in global_layers else 640
        shape.append(T((pages, 2 * nkv, d // 4, 4, page), E))
    return shape


def main():
    layers = tuple(range(count))
    gl = (
        tuple(i for i in layers if i % 4 == 1)
        if count > 1
        else (0,)
        if which == "global"
        else ()
    )
    kinds = (
        ("fp8",) + ("fp4",) * (count - 1)
        if os.environ.get("FP8_EXPERT")
        else ("fp4",) * count
    )
    capture = () if not os.environ.get("CAPTURE112") else (0,)
    desc = topologies.get_topology_desc(
        platform="tpu", topology_name="tpu7x:2x2x1", chips_per_host_bounds=(2, 2, 1)
    )
    mesh = Mesh(mesh_utils.create_device_mesh((1,), desc.devices[:1]), ("model",))
    print("MESH", mesh, desc.devices[0].device_kind, flush=True)
    f = G.build_stage(layers, kinds, gl, capture)
    args = args_for(rows, count, gl, kinds)
    assert len(args) == G.N_STEP_ARGS + G.N_DENSE_WEIGHTS + count * 5
    spec = NamedSharding(mesh, P("model"))
    avals = [T(a.shape, a.dtype, sharding=spec) for a in args]
    n_out = 1 + bool(capture) + count
    sh = jax.shard_map(
        f,
        mesh=mesh,
        in_specs=(P("model"),) * len(args),
        out_specs=(P("model"),) * n_out,
        check_vma=False,
    )
    print("CONFIG", rows, count, gl, capture, kinds, len(args), flush=True)
    k0 = len(args) - count
    with jax.set_mesh(mesh):
        start = time.monotonic()
        lower = jax.jit(
            sh,
            donate_argnums=tuple(range(k0, len(args))),
            out_shardings=(spec,) * n_out,
            keep_unused=True,
        ).lower(*avals)
        print("TIME lowered", time.monotonic() - start, flush=True)
        comp = lower.compile()
        print(
            "TIME compiled",
            time.monotonic() - start,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            flush=True,
        )
        print("MEMORY", comp.memory_analysis(), flush=True)
        print("CUSTOM", comp.as_text().count("tpu_custom_call"), flush=True)


if __name__ == "__main__":
    main()
