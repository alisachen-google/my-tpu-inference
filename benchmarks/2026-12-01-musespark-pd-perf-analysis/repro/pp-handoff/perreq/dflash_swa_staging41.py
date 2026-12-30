"""Isolated comparison of the actual SWA kernel with different staging depths."""

import hashlib
import json
import time

import jax
import jax.numpy as jnp
import msgspec
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from sglang_tpu.megakernels.dflash_megakernel.config import DFlashMKConfig
from sglang_tpu.megakernels.dflash_megakernel.kernel import _swa_attention


def make(b, q, pages, interpret=False):
    cfg = msgspec.structs.replace(
        DFlashMKConfig.for_muse_spark(
            b=b, tp=8, block_size=q, weight_dtype="bfloat16", kv_dtype="fp8_e4m3"
        ),
        kv_chunk_pages=pages,
    ).validate()
    assert (
        cfg.page_size,
        cfg.sliding_window,
        cfg.kv_packing,
        cfg.max_pages_per_req,
    ) == (256, 2048, 4, 10)
    assert cfg.rows % 8 == 0

    def kernel(pool, lens, table, qbuf, kbuf, vbuf, out, cache, sem):
        _swa_attention(
            kv_hbm=pool,
            kv_lens_ref=lens,
            page_indices_ref=table,
            q_ref=qbuf,
            k_ref=kbuf,
            v_ref=vbuf,
            attn_out_ref=out,
            kv_chunk_ref=cache,
            kv_sems_ref=sem,
            cfg=cfg,
        )

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    op = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((cfg.rows, cfg.q_dim), jnp.float32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM), smem, smem, vmem, vmem, vmem],
        out_specs=vmem,
        scratch_shapes=[
            pltpu.VMEM((2, pages, 256, 1, 4, 128), jnp.float8_e4m3fn),
            pltpu.SemaphoreType.DMA((2, pages)),
        ],
        interpret=interpret,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=cfg.vmem_limit_bytes),
        name=f"swa_p{pages}_b{b}_q{q}",
    )
    return op


def inputs(b, q, case, seed):
    rng = np.random.default_rng(seed)

    def values(shape):
        return rng.standard_normal(shape, dtype=np.float32) * np.float32(0.33)

    lens = np.array(case, dtype=np.int32)
    assert len(lens) == b
    buf = values((1 + 10 * b, 256, 1, 4, 128))
    buf[..., 2:, :] = 0
    buf[0] = np.nan
    table = 1 + rng.permutation(10 * b).astype(np.int32).reshape(b, 10)
    for j in range(b):
        for p in range(10):
            page = table[j, p]
            left = max(0, lens[j] - 2047 - p * 256)
            right = min(256, lens[j] - p * 256)
            if left >= right:
                table[j, p] = 0
            else:
                buf[page, :left] = np.nan
                buf[page, right:] = np.nan
    kv = np.array(buf, dtype=jnp.float8_e4m3fn)
    q0 = values((q * b, 1024))
    k, v = [
        np.asarray(np.asarray(values((q * b, 128)), jnp.float8_e4m3fn), np.float32)
        for _ in range(2)
    ]
    return kv, lens + q, table.reshape(-1), q0, k, v


def check(x, y):
    aa, bb = map(np.asarray, (x, y))
    if not (np.isfinite(aa).all() and np.isfinite(bb).all()):
        raise AssertionError("masked NaN leaked")
    if not np.array_equal(aa.view(np.uint32), bb.view(np.uint32)):
        raise AssertionError(
            (
                "bit difference",
                np.count_nonzero(aa.view(np.uint32) != bb.view(np.uint32)),
                float(abs(aa - bb).max()),
            )
        )


def test_swa_interpret():
    for b, q in [(2, 4), (1, 8)]:
        for i, case in enumerate(
            [[0, 2306], [2051, 2110], [2048, 2304], [2302, 2309], [769, 1]]
        ):
            args = tuple(
                map(
                    jnp.asarray, inputs(b, q, (case if b == 2 else [case[-1]]), 434 + i)
                )
            )
            x = make(b, q, 4, True)(*args)
            y = make(b, q, 3, True)(*args)
            check(x, y)


def measure():
    assert (
        jax.default_backend() == "tpu"
        and jax.local_device_count() == 8
        and jax.process_count() == 1
    )
    print(
        "VERSION",
        jax.__version__,
        jax.devices()[0].device_kind,
        jax.local_device_count(),
        flush=True,
    )
    for b, q in [(4, 8), (8, 4), (3, 8), (6, 4), (2, 8), (2, 4), (1, 8)]:

        def build(p):
            f = make(b, q, p)

            def run(pool, lens, table, x, k, v, steps):
                def body(_, r):
                    return f(pool, lens, table, r, k, v)

                return jax.lax.fori_loop(0, steps, body, x)

            return jax.pmap(run, in_axes=(0, 0, 0, 0, 0, 0, None))

        fun = {p: build(p) for p in (4, 3, 2)}
        for i, ctx in enumerate(
            [
                [2072, 2192, 2165, 2283, 2211, 2148, 2217, 2293],
                [2047, 2048, 2049, 2304, 2114, 2086, 2285, 2167],
                [0, 1, 256, 767, 769, 1025, 1536, 2020],
                [2305, 2306, 2309, 2310, 2307, 2308, 2306, 2305],
            ]
        ):
            rng = np.random.default_rng(b * 7 + q * 9 + i * 100)
            cases = [np.roll(ctx, rank)[:b].tolist() for rank in range(8)]
            args = tuple(
                np.stack(col)
                for col in zip(
                    *(inputs(b, q, c, 2100 + i * 8 + r) for r, c in enumerate(cases))
                )
            )
            devices = jax.local_devices()
            mesh = jax.sharding.Mesh(np.asarray(devices), ("i",))
            sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("i"))
            args = jax.block_until_ready(
                tuple(jax.device_put(a, sharding) for a in args)
            )

            def go(p, steps):
                return jax.block_until_ready(fun[p](*args, np.int32(steps)))

            y = {p: go(p, 1) for p in fun}
            for p in (3, 2):
                check(y[4], y[p])
            h = hashlib.sha256(np.asarray(y[4]).tobytes()).hexdigest()
            timing = {}
            if i < 2:
                z = {p: go(p, 128) for p in fun}
                for p in (3, 2):
                    check(z[4], z[p])
                for _ in range(15):
                    for p in rng.permutation([4, 3, 2]):
                        t = time.perf_counter_ns()
                        go(p, 256)
                        timing.setdefault(str(p), []).append(
                            (time.perf_counter_ns() - t) / 256000
                        )
            out = {"b": b, "q": q, "case": i, "sha256": h, "us": timing}
            print("SWAKV", json.dumps(out), flush=True)
        jax.clear_caches()
    print("SWAKV_PASS", flush=True)


if __name__ == "__main__":
    measure()
