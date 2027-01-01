"""Compile a 62-layer TP8 decode target with an offline TPU7x topology.

Run from the source checkout under test with its JAX test dependencies and
libtpu. Only abstract arguments are supplied. The output is a compiler
schedule of the main custom call. No hardware executes and by default the cache
scatter is outside this graph. --scatter uses the actual decode and KV
write body, including donated cache pools. Other serving logic is excluded.
Use a separate empty report directory per invocation.
"""

import argparse
import os
import resource
import runpy
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.update(
    {
        "SGLANG_TPU_KV_PACK_HEADS": "1",
        "SGLANG_TPU_MUSE_MEGAKERNEL": "1",
        "SGLANG_TPU_MUSE_MK_ATTN_COL_MASK": "1",
        "SGLANG_TPU_MK_FOLD_ATTN_SCALE": "1",
        "SGLANG_TPU_USE_SEQ_ALONG_LANE_KV": "1",
        "SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS": "512",
        "SGLANG_TPU_MK_SAL_FP8_DOT": "2",
        "SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK": "1",
        "SGLANG_TPU_RPA_EXP2_SOFTMAX": "1",
        "SGLANG_TPU_RPA_ONES_V": "1",
        "SGLANG_TPU_RPA_TRANSPOSED": "1",
        "SGLANG_TPU_MUSE_MK_OPT": "1",
        "SGLANG_TPU_MUSE_MK_QBLOCK": "256",
        "SGLANG_TPU_MUSE_MK_EXPERT_GROUP": "15",
        "SGLANG_TPU_MUSE_MK_Q4_EXACT_ROWS": "24,48",
    }
)
os.environ["SGLANG_TPU_MK_TRACE_REGIONS"] = "0"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("query", type=int, choices=(4, 8))
parser.add_argument("requests", type=int, choices=range(1, 13))
parser.add_argument("report", type=Path, nargs="?", default=Path("/report"))
parser.add_argument(
    "--unified",
    action="store_true",
    help="Model shared physical KV pools and multiple SWA page groups.",
)
parser.add_argument(
    "--aligned-swa-input",
    action="store_true",
    help="Supply already aligned groups when the kernel streams SWA page windows. Diagnostic only.",
)
parser.add_argument(
    "--scatter",
    action="store_true",
    help="Include the KV write and donate cache inputs.",
)
parser.add_argument(
    "--no-vmem-msa",
    action="store_true",
    help="Offline sensitivity check only. Disable compiler VMEM assignment for surrounding HLO.",
)
opts = parser.parse_args()
q_width, batch = opts.query, opts.requests
report = opts.report.resolve()
if any(ch.isspace() for ch in str(report)):
    raise SystemExit("Use a path without whitespace")
report.mkdir(parents=True, exist_ok=True)
if any(f.name != "stat" for f in report.iterdir()):
    raise SystemExit("Report directory already contains a dump")
(report / "stat").mkdir(exist_ok=True)
if any((report / "stat").iterdir()):
    raise SystemExit("Profile directory is nonempty")
os.environ["SGLANG_TPU_MUSE_MK_MAX_ROWS"] = str(
    max(32, ((q_width * batch + 15) // 16) * 16)
)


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
os.environ["LIBTPU_INIT_ARGS"] += (
    f" --xla_jf_dump_to={report}"
    f" --xla_jf_dump_static_llo_profile_to={report}/stat"
    " --xla_jf_dump_llo_pass_label_regex=.*(final_bundles|hlo-details).*"
)
if opts.no_vmem_msa:
    os.environ["LIBTPU_INIT_ARGS"] += " --xla_gf_vmem_memory_space_assignment=false"
    print("OFFLINE control: disabled VMEM memory-space assignment", flush=True)
import jax  # noqa: E402
import jax.numpy as j  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

defs = runpy.run_path(
    "test/registered/unit/hardware_backend/tpu/test_muse_megakernel_config.py"
)
from sglang_tpu.megakernels.muse_megakernel.common import (  # noqa: E402
    consts,
    plan,
    scratch,
)
from sglang_tpu.megakernels.muse_megakernel.decode.tp import kernel  # noqa: E402

T = jax.ShapeDtypeStruct
E = j.float8_e4m3fn
F = j.float32
U = j.int32
B = j.bfloat16


def shapes(c):
    R, L, D = c.rows, c.n_layers, c.head_dim
    H, He, Il = c.hidden, c.expert_hidden, c.inter_local
    hq, hk = c.q_heads, c.kv_heads
    dim = c.n_pages_entries
    from sglang_tpu.megakernels.muse_megakernel.common.tables import (
        table_entries_padded,
    )

    if opts.aligned_swa_input and not c.swa_window_table:
        raise ValueError("Aligned control only applies to a streamed SWA page table")
    stride = table_entries_padded(c) if opts.aligned_swa_input else dim
    print("SWA", c.swa_window_table, c.n_swa_groups, dim, stride, flush=True)
    shapes = [
        T((2,), U),
        T((R,), U),
        T((dim,), U),
        T((c.n_swa_groups * stride,), U),
        T((R, H), B),
    ]
    by_name = dict(
        rope=T((c.max_position, D * 2), F),
        final_norm=T((8, H), F),
        smalls=T((L, consts.SMALL_ROWS, H), F),
        wqkvg=T((L, H, (hq + hk) * D * 2), E),
        wo=T((L, hq * D, H), E),
        wpool=T((L, H, He // c.tp), E),
        wrouter=T((L, H, c.n_experts), B),
        wunpool=T((L, He, H // c.tp), E),
    )
    shapes.extend(by_name[k] for k in scratch.WEIGHT_NAMES)
    for unit in plan.expert_units(c):
        prefix = ((unit[2] - unit[1],) if unit[0] == "group" else ()) + (c.n_experts,)
        fp4 = c.expert_kinds[unit[1]] == "fp4"
        pack = 8 if fp4 else 4
        for k, n in ((He, Il * 2), (Il, He)):
            shapes.extend(
                [
                    T((*prefix, k // pack, n), U),
                    T((*prefix, k // c.qblock if fp4 else 2, n), B),
                ]
            )
    # One abstract rank of the FULL and SWA pools used for this comparison.
    shapes.extend(
        T(
            (
                (25840 if opts.unified or i in c.global_layers else 1609),
                c.kv_heads * 2,
                D // 4,
                4,
                c.page_size,
            ),
            E,
        )
        for i in range(c.n_kv_buffers)
    )
    return shapes


def main():
    q, n = q_width, batch
    ops = defs["ops"]
    # Five hidden-state captures and 256 tokens per page.
    geo = defs["_GEOMETRY"]
    kinds = defs["_KINDS"]
    mk = SimpleNamespace(
        geo=geo,
        tp_size=8,
        kinds=kinds,
        max_position=1048576,
        chunk_pages=ops._CHUNK_PAGES,
        kv_packed=True,
        expert_groups=ops.expert_groups_of(kinds, 15),
        moe_mode="tp",
    )
    c = ops.MuseMegakernel.config(
        mk,
        rows=ops.step_rows(q * n, 8, "tp"),
        q=q,
        n_req=n,
        n_page_entries=4098 * n,
        page_size=256,
        capture=(1, 16, 30, 44, 59),
        kv_sal=True,
        kv_sal_fp8=True,
        unified_kv=opts.unified,
    ).validate()
    print(
        "RUNTIME",
        c.rows,
        c.rows_per_req,
        c.n_req,
        c.capture_layers,
        c.pages_per_seq,
        c.row_tile,
        c.ring_slots,
        c.fold_f or c.fold_o,
        c.global_layers,
        flush=True,
    )
    assert c.n_layers == 62 and c.page_size == 256 and c.pages_per_seq == 4098
    args = shapes(c)
    n_out = 3
    if opts.scatter:
        from unittest.mock import patch

        # Intercept only the Torch export wrapper. Keep the production body,
        # including both Pallas calls, their page table handling and I/O order.
        with patch.object(ops, "_export_program", lambda body, **kw: (body, kw)):
            f, desc0 = ops._build_callable(c, c.tp)
        assert desc0["n_args"] == len(args) and desc0["tp"] == c.tp
        assert desc0["kv0"] == len(args) - c.n_kv_buffers
        n_out = desc0["n_out"]
        assert n_out == 2 + c.n_kv_buffers
        print("BODY", desc0["tag"], desc0["kv0"], n_out, flush=True)
    else:
        f = kernel.megakernel_call(c)
    from jax.experimental import mesh_utils, topologies
    from jax.sharding import NamedSharding

    desc = topologies.get_topology_desc(
        platform="tpu", topology_name="tpu7x:2x2x1", chips_per_host_bounds=(2, 2, 1)
    )
    mesh = Mesh(mesh_utils.create_device_mesh((c.tp,), desc.devices), ("model",))
    print("MESH", desc.devices[0].device_kind, mesh, flush=True)
    global_args = [
        T(
            (a.shape[0] * c.tp, *a.shape[1:]),
            a.dtype,
            sharding=NamedSharding(mesh, P("model")),
        )
        for a in args
    ]
    shard = jax.shard_map(
        f,
        mesh=mesh,
        in_specs=(P("model"),) * len(args),
        out_specs=(P("model"),) * n_out,
        check_vma=False,
    )
    assert len(args) == 37 + c.n_kv_buffers and len(desc.devices) == c.tp

    def stamp(what, start):
        print(
            "TIME",
            what,
            round(time.perf_counter() - start, 3),
            "RSS_MiB",
            round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            flush=True,
        )
        return time.perf_counter()

    print(
        "CONFIG",
        q,
        n,
        c.rows,
        c.n_layers,
        c.vmem_limit_bytes,
        c.n_kv_buffers,
        len(args),
        flush=True,
    )
    print("JAX", jax.__version__, flush=True)
    start = time.perf_counter()
    with jax.set_mesh(mesh):
        if opts.scatter:

            def fn(*xs):
                return tuple(shard(*xs))

            program = jax.jit(
                fn,
                donate_argnums=tuple(range(desc0["kv0"], len(args))),
                keep_unused=True,
                out_shardings=(NamedSharding(mesh, P("model")),) * n_out,
            )
        else:
            program = jax.jit(shard)
        lowered = program.lower(*global_args)
        start = stamp("lowered", start)
        compiled = lowered.compile()
        stamp("compiled", start)
        print("MEMORY", compiled.memory_analysis(), flush=True)
        print("NOTE", "Use compile status and static bundle counts only", flush=True)
        hlo = compiled.as_text()
        assert hlo.count("tpu_custom_call") == (2 if opts.scatter else 1)
        print("CUSTOM", len(hlo), hlo.count("tpu_custom_call"), flush=True)


if __name__ == "__main__":
    main()
