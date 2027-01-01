"""Export TP8 Muse forward and KV writes with shape-only arguments on the host.

Select TPU as the export target on a virtual 8-way CPU mesh. This checks JAX
and Mosaic frontend compatibility only. No TPU binaries or weights are loaded.
"""

from pp_owner_replay import get
from test_muse_megakernel_config import _mock_tpu7x
import jax
import jax.numpy as j
import sys
from jax.sharding import PartitionSpec as P
from sglang_tpu.megakernels.muse_megakernel.decode.tp import kernel as K
from sglang_tpu.megakernels.muse_megakernel.common.plan import expert_units
from sglang_tpu.megakernels.muse_megakernel.common.consts import SMALL_ROWS


def lower(n, unified):
    c = get(n, capture=(1, 16, 30, 44, 59), unified=unified)
    if n == 5:
        assert c.ring_slots == 11 and c.row_tile == 16 and c.rows == 48
    print("kv buffers", c.n_kv_buffers, "ring", c.ring_slots)
    print(
        n,
        c.rows,
        c.n_layers,
        c.kv_sal_fp8,
        c.swa_window_table,
        c.qblock,
        c.expert_groups,
    )
    L = c.n_layers
    ft, bf, fp, i = j.float32, j.bfloat16, j.float8_e4m3fn, j.int32
    args = []

    def put(dt, *shape):
        args.append(jax.ShapeDtypeStruct((shape[0] * 8, *shape[1:]), dt))

    put(i, 2)
    put(i, c.rows)
    put(i, n * 4098)
    # The unified pool concatenates the page tables of all its sliding-window groups.
    put(i, n * 4098 * (1 + max(c.swa_group_map, default=0)))
    put(bf, c.rows, c.hidden)
    put(ft, c.max_position, 128)
    put(ft, 8, 8192)
    put(ft, L, SMALL_ROWS, 8192)
    for a, b, dt in [
        (8192, 2304, fp),
        (1024, 8192, fp),
        (8192, 512, fp),
        (8192, 256, bf),
        (4096, 1024, fp),
    ]:
        put(dt, L, a, b)
    for u in expert_units(c):
        f4 = c.expert_kinds[u[1]] == "fp4"
        p = (u[2] - u[1], 256) if u[0] == "group" else (256,)
        for h, w in [(4096, 1024), (512, 4096)]:
            put(i, *p, h // (8 if f4 else 4), w)
            put(bf, *p, h // 256 if f4 else 2, w)
    kv0 = len(args)
    for _ in range(c.n_kv_buffers):
        put(fp, 65536, 4, 16, 4, 256)
    mesh = jax.make_mesh((8,), ("model",), axis_types=(jax.sharding.AxisType.Auto,))
    with _mock_tpu7x(), jax.set_mesh(mesh):
        forward = K.megakernel_call(c)
        store = K.kv_write_call(c)

        def call(*xs):
            hid, aux, new = forward(*xs)
            kv = store(*xs[:4], new, *xs[kv0:])
            return (hid, aux, *kv)

        fn = jax.shard_map(
            call,
            mesh=mesh,
            in_specs=(P("model"),) * len(args),
            out_specs=(P("model"),) * (2 + c.n_kv_buffers),
            check_vma=False,
        )
        program = jax.export.export(
            jax.jit(fn, donate_argnums=tuple(range(kv0, len(args)))), platforms=("tpu",)
        )(*args)
        ir = program.mlir_module()
        print(
            "TPU export",
            n,
            "R",
            c.rows,
            "size",
            len(ir),
            "custom",
            ir.count("tpu_custom_call"),
        )
        assert ir.count("tpu_custom_call") >= 2


if __name__ == "__main__":
    for z in sys.argv[1:]:
        lower(abs(int(z)), int(z) > 0)
