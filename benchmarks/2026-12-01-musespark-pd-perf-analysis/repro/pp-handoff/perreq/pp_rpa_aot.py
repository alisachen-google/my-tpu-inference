"""Single-device offline TPU7x lowering of PP prefill batched attention.
The operands are abstract only. Includes schedule generation and donated KV.
"""

from pathlib import Path
import argparse
import functools
import os
import resource
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("rows", type=int)
parser.add_argument(
    "--groups",
    type=int,
    default=1,
    help="Adjacent four-head groups sharing one KV argument",
)
parser.add_argument("--swa", action="store_true")
parser.add_argument("--head0", type=int, default=0)
parser.add_argument("--pages", type=int, default=19648)
parser.add_argument("--slots", type=int, default=16)
parser.add_argument("--report", type=Path, default=Path("/report"))
parser.add_argument(
    "--no-vmem-msa",
    action="store_true",
    help="Offline diagnostic for HLO VMEM fragmentation only",
)
opts = parser.parse_args()
report = opts.report.resolve()
report.mkdir(parents=True, exist_ok=True)
if any(x.name != "stat" for x in report.iterdir()):
    raise ValueError("Use an empty directory")
(report / "stat").mkdir(exist_ok=True)
if any((report / "stat").iterdir()):
    raise ValueError("Nonempty profile directory")
if (
    (opts.rows != 512 and opts.rows % 1024)
    or opts.head0 not in range(0, 32, 4)
    or opts.rows <= 0
):
    raise ValueError("Invalid PP shape")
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
os.environ["LIBTPU_INIT_ARGS"] = (
    args
    + " --xla_tpu_use_enhanced_launch_barrier=true"
    + f" --xla_jf_dump_to={report} --xla_jf_dump_static_llo_profile_to={report}/stat"
    + " --xla_jf_dump_llo_pass_label_regex=.*(final_bundles|hlo-details).*"
)
if opts.no_vmem_msa:
    os.environ["LIBTPU_INIT_ARGS"] += " --xla_gf_vmem_memory_space_assignment=false"
    print("OFFLINE VMEM assignment disabled", flush=True)
import jax  # noqa: E402
import jax.numpy as j  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402
from jax.experimental import topologies  # noqa: E402
from sglang_tpu.megakernels.muse_megakernel.prefill.pp.rpa import rpa_group, sprpa  # noqa: E402
from sglang_tpu.attention.pallas.batched_rpa import transposed  # noqa: E402


def main():
    desc = topologies.get_topology_desc(
        platform="tpu", topology_name="tpu7x:2x2x1", chips_per_host_bounds=(2, 2, 1)
    )
    dev = desc.devices[0]
    print("MESH", dev.device_kind, jax.__version__, flush=True)
    mesh = Mesh(np.array([dev]), ("model",))
    spec = NamedSharding(mesh, P())

    def arr(shape, dtype=j.int32):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=spec)

    n = opts.rows
    h = opts.slots
    fp8 = j.float8_e4m3fn
    args = (
        arr((2, n, 4, 2, 128), j.bfloat16),
        arr((4, 16, 4, n), fp8),
        arr((opts.pages, 32, 16, 4, 256), fp8),
        arr((h,)),
        arr((h * 4096,)),
        arr((h + 1,)),
        arr((3,)),
    )
    orig = sprpa.rpa_configs

    def observe(**kw):
        cfg = orig(**kw)
        print(
            "RPA",
            cfg.bq_sz,
            cfg.bq_c_sz,
            cfg.bkv_sz,
            transposed.skip_group_tokens(cfg),
            transposed.skips_pad_q(cfg),
            transposed.skip_pad_q_max_rows(cfg),
            flush=True,
        )
        return cfg

    sprpa.rpa_configs = observe
    fn = functools.partial(
        rpa_group,
        head0=opts.head0,
        num_q_heads=16,
        sm_scale=64**-0.5,
        sliding_window=2048 if opts.swa else None,
        blocks=(512 if opts.swa or n == 512 else 1024, 1024),
        skip_zero_roll_stitch=True,
        out_head_norm_eps=1e-5,
    )
    if opts.groups < 1 or opts.head0 + 4 * opts.groups > 32:
        raise ValueError("KV groups outside the layer")
    if opts.groups > 1:
        one = fn

        def grouped(q, kvn, kv, kl, pages, cu, d, *more):
            # Independent query / incoming KV per group, one donated KV store.
            inputs = (q, kvn, *more)
            output = []
            for i in range(opts.groups):
                oq, kv = one(
                    inputs[2 * i],
                    inputs[2 * i + 1],
                    kv,
                    kl,
                    pages,
                    cu,
                    d,
                    head0=opts.head0 + 4 * i,
                )
                output.append(oq)
            return (*output, kv)

        fn = grouped
        args = (*args, *(args[:2] * (opts.groups - 1)))
    start = time.perf_counter()
    with jax.set_mesh(mesh):
        model = jax.jit(
            fn, donate_argnums=(2,), out_shardings=(spec,) * (1 + opts.groups)
        )
        lo = model.lower(*args)
        print("TIME lowered", round(time.perf_counter() - start, 3), flush=True)
        lo_text = lo.as_text()
        if opts.groups > 1:
            (report / "lower.hlo").write_text(lo_text)
        obj = lo.compile()
        text = obj.as_text()
        (report / "output.hlo").write_text(text)
        print(
            "CUSTOM",
            len(lo_text),
            len(text),
            text.count("tpu_custom_call"),
            "RSS",
            round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            "elapsed",
            round(time.perf_counter() - start, 3),
            flush=True,
        )
        if "tpu_custom_call" not in text:
            raise ValueError("Missing attention")


if __name__ == "__main__":
    main()
