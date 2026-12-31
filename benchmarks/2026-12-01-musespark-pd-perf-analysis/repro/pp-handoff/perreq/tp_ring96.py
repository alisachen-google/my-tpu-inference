"""Trace the TP8 decode target on a CPU host using serving operand shapes.

Run this script in the candidate checkout with the CPU unit test environment.
The named JAXPR counts are static sites. No hardware cycles or model outputs
are measured. An optional QUERY REQUEST_COUNT pair chooses a shape.
"""

from collections import Counter
from pathlib import Path
import json
import os
import runpy
import sys
import numpy as np

os.environ["JAX_NUM_CPU_DEVICES"] = "8"
os.environ["SGLANG_TPU_MK_TRACE_REGIONS"] = "1"
for line in Path("benchmark/tpu/recipe/muse_decode_bench.env").read_text().splitlines():
    if line.startswith("SGLANG_"):
        key, val = line.split("=", 1)
        os.environ[key] = val.strip('"')
q_width, batch = map(int, sys.argv[1:3] or (8, 4))
os.environ["SGLANG_TPU_MUSE_MK_MAX_ROWS"] = str(
    max(32, ((q_width * batch + 15) // 16) * 16)
)

import jax  # noqa: E402
import jax.numpy as j  # noqa: E402
from jax.sharding import Mesh, PartitionSpec as P  # noqa: E402

defs = runpy.run_path(
    "test/registered/unit/hardware_backend/tpu/test_muse_megakernel_config.py"
)
from sglang_tpu.megakernels.muse_megakernel.common import scratch, consts, plan  # noqa: E402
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
    shapes = [
        T((2,), U),
        T((R,), U),
        T((dim,), U),
        T((c.n_swa_groups * dim,), U),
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
    shapes.extend(
        T((512, c.kv_heads * 2, D // 4, 4, c.page_size), E)
        for _ in range(c.n_kv_buffers)
    )
    return shapes


def main():
    q, n = q_width, batch
    c = defs["_q4_config"](q, n)
    assert c.n_layers == 62 and c.page_size == 256 and c.pages_per_seq == 4098
    args = shapes(c)
    f = kernel.megakernel_call(c)
    mesh = Mesh(np.array(jax.devices("cpu")), ("model",))
    global_args = [T((a.shape[0] * c.tp, *a.shape[1:]), a.dtype) for a in args]
    shard = jax.shard_map(
        f,
        mesh=mesh,
        in_specs=(P("model"),) * len(args),
        out_specs=(P("model"),) * 3,
        check_vma=False,
    )
    assert len(args) == 99 and len(jax.devices()) == c.tp
    program = jax.make_jaxpr(shard)(*global_args)
    counts = Counter()
    dots = Counter()

    by_name = Counter()
    waits = Counter()
    first = set()
    input_shapes = Counter()

    def record(x, caller):
        if isinstance(x, (list, tuple)):
            for child in x:
                record(child, caller)
        elif hasattr(x, "eqns"):
            for eq in x.eqns:
                primitive = str(eq.primitive)
                args = tuple(getattr(v.aval, "shape", None) for v in eq.invars)
                if "dma" in primitive:
                    if primitive not in first:
                        first.add(primitive)
                        print(primitive, str(args)[:260], list(eq.params), flush=True)
                    input_shapes[str((primitive, args[0]))] += 1
                if (
                    primitive == "dma_wait"
                    and len(args[0]) == 6
                    and args[0][0] == c.kv_ring
                    and args[0][-4:-1] == c.sal_block[:3]
                ):
                    waits[caller] += 1
                if primitive == "dma_start" and args[0] == (512, *c.sal_block):
                    by_name[str(eq.source_info.name_stack)] += 1
                    counts[caller + "." + primitive] += 1
                if primitive == "dot_general":
                    dots[str(args)] += 1
                for key, val in eq.params.items():
                    record(val, primitive + "." + key)

    record(program, "root")
    exp = jax.export.export(jax.jit(shard), platforms=("tpu",))(*global_args)
    assert "tpu_custom_call" in exp.mlir_module()
    print(
        json.dumps(
            dict(
                q=q,
                requests=n,
                rows=c.rows,
                inputs=len(args),
                sites=dict(counts),
                waits=dict(waits),
                total=sum(counts.values()),
                stages=dict(by_name),
                operands=dict(input_shapes),
                dots=dict(dots),
                exported=True,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    with defs["_mock_tpu7x"]():
        main()
