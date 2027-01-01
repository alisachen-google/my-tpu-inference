"""CPU Pallas comparison for active global queries in two-group tiles.
Runs two different complete KV blocks and a masked boundary in sequence.
No model weights or TPU sessions are used.
"""

import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from types import SimpleNamespace as NS
from sglang_tpu.attention.pallas.batched_rpa import transposed as tr


def make(hd, heads, kv, nk):
    return NS(
        aligned_num_q_heads_per_kv_head=heads,
        aligned_kv_head_dim=hd,
        bkv_sz=nk,
        bq_c_sz=32,
        bq_sz=512,
        model=NS(num_kv_heads=kv, sliding_window=None, mask_value=-1e30),
        serve=NS(
            skip_pad_q=True, no_max=True, skip_pad_q_group=256, skip_full_tile_mask=True
        ),
        acct_scratch_shape=(kv, hd + 8, 512 * heads),
    )


def program(cfg, mask):
    out = jax.ShapeDtypeStruct(cfg.acct_scratch_shape, jnp.float32)
    limit = tr.skip_pad_q_max_rows(cfg, apply_mask=mask)
    assert tr.skips_pad_q(cfg) and limit == (0 if mask else 384)

    def run(k, v, q, count, acc, result):
        result[...] = acc[...]

        def update(n=None):
            tr.tile(
                0,
                k[...],
                v[...],
                None,
                None,
                result,
                q,
                processed_q_len=jnp.int32(0),
                processed_kv_len=jnp.int32(0),
                apply_mask=mask,
                cfgs=cfg,
                q_rows=n,
            )

        if not limit:
            return update()
        pl.when(count[0] <= limit)(lambda: update(count[0]))
        pl.when(count[0] > limit)(update)

    return pl.pallas_call(run, out_shape=out, interpret=True)


def check(cfg, sizes):
    rng = np.random.default_rng(2027)

    def fp8(shape):
        return jnp.asarray(rng.normal(0, 0.08, shape), dtype=jnp.float8_e4m3fn)

    h = cfg.aligned_num_q_heads_per_kv_head
    kv = cfg.model.num_kv_heads
    v = cfg.aligned_kv_head_dim
    q = fp8((kv, 2 * v, cfg.bq_sz * h))
    start = jnp.zeros(cfg.acct_scratch_shape, jnp.float32)
    plain, masked = program(cfg, False), program(cfg, True)
    inputs = [
        (f, fp8((1, kv, v, cfg.bkv_sz)), fp8((1, kv, v, cfg.bkv_sz)))
        for f in (plain, plain, masked)
    ]

    def sequence(n):
        result = start
        for f, k, value in inputs:
            result = f(k, value, q, jnp.array([n], dtype=jnp.int32), result)
            yield np.asarray(result)

    ref = list(sequence(512))
    comparisons = 0
    for n in sizes:
        used = min(n, 512) * h
        rounded = min((n + 127) // 128 * 128, 512) * h
        for step, (x, y) in enumerate(zip(sequence(n), ref)):
            assert np.all(np.isfinite(x))
            np.testing.assert_array_equal(x[..., :used], y[..., :used])
            comparisons += x[..., :used].size
            if step < 2:
                np.testing.assert_array_equal(x[..., :rounded], y[..., :rounded])
                assert np.count_nonzero(x[..., rounded:]) == 0
            else:
                assert np.all(x[:, v, :used] > 0)
                normalized = x[:, :v, :used] / x[:, v : v + 1, :used]
                gold = y[:, :v, :used] / y[:, v : v + 1, :used]
                np.testing.assert_array_equal(normalized, gold)
                comparisons += normalized.size
    print("PASS", kv, h, v, cfg.bkv_sz, len(sizes), comparisons, flush=True)


if __name__ == "__main__":
    with jax.default_device(jax.devices("cpu")[0]):
        check(make(8, 2, 1, 64), range(1, 513))
        check(
            make(64, 8, 2, 1024),
            [
                1,
                63,
                64,
                65,
                127,
                128,
                129,
                191,
                192,
                193,
                255,
                256,
                257,
                319,
                320,
                321,
                383,
                384,
                385,
                447,
                448,
                449,
                511,
                512,
                513,
                1024,
            ],
        )
