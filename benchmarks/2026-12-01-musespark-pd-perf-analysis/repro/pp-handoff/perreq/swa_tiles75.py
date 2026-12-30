"""CPU diagnostic for grouped sliding-window RPA.

Run inside the integrated PP tree on a CPU host with its JAX and unit-test
dependencies. Compare the real Pallas tile math using the two interpreted
schedules. Supplying already gathered KV, doing float32 division on the host
and inspecting pre-packing output cannot validate TPU DMA, rounding or speed.
"""

from dataclasses import replace
from functools import partial
import json
import runpy
from unittest.mock import patch

import jax
import jax.numpy as jnp
import jax.experimental.pallas.tpu as pltpu
import numpy as np

defs = runpy.run_path(
    "test/registered/unit/hardware_backend/tpu/test_muse_megakernel_config.py"
)
from sglang_tpu.megakernels.muse_megakernel.prefill.sptp import rpa  # noqa: E402
from sglang_tpu.attention.pallas.batched_rpa import schedule, transposed, utils  # noqa: E402

H, G, D = 2, 8, 64
W, PAGE = 2048, 256
BQ, BK = 512, 1024
QTYPE, KTYPE = jnp.bfloat16, jnp.float8_e4m3fn


def config():
    a = rpa.rpa_configs(
        num_q_heads=H * G,
        num_kv_heads=H,
        head_dim=D,
        total_q_tokens=8192,
        num_seqs=16,
        num_page_indices=16 * 128,
        dtype_q=jnp.dtype(QTYPE),
        dtype_kv=jnp.dtype(KTYPE),
        page_size=PAGE,
        sm_scale=D**-0.5,
        sliding_window=W,
        vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes,
        blocks=(BQ, BK),
    )
    return replace(
        a,
        serve=replace(
            a.serve, kv_cache_row0=0, skip_zero_roll_stitch=True, out_head_norm_eps=1e-5
        ),
    )


def schedules(cfg, lengths, prefixes, use_page):
    n = len(prefixes)
    assert len(lengths) == n and sum(lengths) <= cfg.serve.total_q_tokens
    q = np.zeros(cfg.serve.num_seqs, np.int32)
    q[:n] = lengths
    kv = q.copy()
    kv[:n] += prefixes
    cu = np.cumsum([0, *q], dtype=np.int32)
    with patch.object(schedule, "use_swa_page_phase", return_value=use_page):
        # Fresh static cache key per variant. The old path uses the same block math.
        jax.clear_caches()
        s = schedule.generate_rpa_metadata(
            jnp.asarray(cu),
            jnp.asarray(kv),
            jnp.full((3,), n, jnp.int32),
            cfgs=cfg,
            interpret=True,
        )
    out = {}
    for t in range(int(np.asarray(s.actual_steps)[0])):
        i = int(s.s_idx[t, 0])
        if i < 0:
            continue
        block = int(s.q_idx[t, 0])
        start = int(s.k_idx[t, 0]) * (PAGE if use_page else BK)
        out.setdefault((i, block), []).append(start)
    return out


def tile_op(cfg):
    @partial(jax.jit, static_argnames=("kind", "r"))
    def step(acc, k, v, qt, d, *, kind, r):
        a = jax.new_ref(acc)
        qr = jax.new_ref(qt)
        if kind == "tri":
            transposed.tile_tri(k, v, a, qr, rel=r, cfgs=cfg)
        else:
            transposed.tile(
                0,
                k,
                v,
                None,
                None,
                a,
                qr,
                processed_q_len=d,
                processed_kv_len=0,
                apply_mask=kind == "masked",
                cfgs=cfg,
            )
        return a[...]

    return step


def prepare(q, cfg):
    x = q.astype(jnp.float32) * cfg.model.sm_scale * transposed.LOG2E
    hi = x.astype(KTYPE)
    lo = (x - hi.astype(jnp.float32)).astype(KTYPE)
    return (
        jnp.concatenate((hi, lo), axis=-1).reshape(H, BQ * G, 2 * D).transpose(0, 2, 1)
    )


def run_tile(cfg, step, qt, kv, q0, kstarts, rows):
    a = jnp.zeros(cfg.acct_scratch_shape, jnp.float32)
    counts = [0, 0, 0]
    for k0 in kstarts:
        r = q0 - k0
        full = r >= BK - 1 and r + BQ - 1 < W
        tri = not full and rows == BQ and r in transposed.tri_offsets(cfg)
        idx = 0 if full else 1 if tri else 2
        counts[idx] += 1
        k, v = kv[..., k0 : k0 + BK]
        a = step(
            a,
            k[None],
            v[None],
            qt,
            jnp.int32(r),
            kind=["full", "tri", "masked"][idx],
            r=r if tri else -1,
        )
    a = a[:, :, : rows * G]
    denom = a[:, D : D + 1]
    assert bool(jnp.all(denom > 0))
    pre = a[:, :D] / denom
    raw = pre.astype(QTYPE)
    final = utils.head_norm(raw, 1, D, cfg.serve.out_head_norm_eps)
    return [np.asarray(x, dtype=np.float32) for x in (pre, raw, final)], counts


@jax.jit
def dense_1(qt, kv, first_real, first_row):
    # For one KV head, form all 2560 key scores of a group at once.
    k, v = kv
    joined = jnp.concatenate([k, k], axis=0)
    s = jax.lax.dot_general(
        joined, qt, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(QTYPE)
    pos = jnp.arange(qt.shape[1]) // G + W + first_row
    keys = jnp.arange(W + BQ)[:, None]
    delta = pos[None, :] - keys
    mask = (delta >= 0) & (delta < W) & (keys >= first_real)
    p = jnp.exp2(jnp.where(mask, s, jnp.finfo(QTYPE).min))
    v = jnp.concatenate([v.astype(QTYPE), jnp.ones((16, W + BQ), QTYPE)], 0)
    o = jax.lax.dot_general(
        v, p, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    return o[:D] / o[D : D + 1]


def dense_heads(qt, kv, first_real):
    return jnp.stack(
        [
            jnp.concatenate(
                [
                    dense_1(
                        qt[h, :, G * j : G * (j + 32)],
                        kv[:, h],
                        first_real,
                        jnp.int32(j),
                    )
                    for j in range(0, BQ, 32)
                ],
                axis=-1,
            )
            for h in range(H)
        ]
    )


def dense_for(qt, kv, q0, rows):
    # Pad with invalid keys for short contexts and exclude them by zeroing
    # probabilities inside the oracle. Keep a single dense shape for XLA.
    start = q0 - W
    if start < 0:
        tail = kv[..., : q0 + BQ]
        data = jnp.pad(tail, [(0, 0)] * 3 + [(-start, 0)])
    else:
        data = kv[..., start : q0 + BQ]
    return np.asarray(
        dense_heads(qt, data, jnp.int32(max(-start, 0)))[:, :, : rows * G]
    )


def compare(a, b):
    d = a - b
    return [
        int(np.count_nonzero(d)),
        float(np.max(np.abs(d))),
        float(np.linalg.norm(d) / np.linalg.norm(a)),
    ]


def direct_rows(qt, kv, q0, rows, results):
    """Cross-check selected lanes without a JAX matmul or attention schedule.

    Model JAX CPU's bf16 exp2 lowering by rounding ln(2) and the exponent
    argument. Keep the scalar reference products and sums in float64.
    """

    def bf(x):
        return x.astype(QTYPE).astype(np.float64)

    lanes = np.unique(np.linspace(0, rows * G - 1, 16, dtype=int))
    start = max(0, q0 - W + 1)
    stop = q0 + rows
    key, value = np.asarray(kv[..., start:stop], dtype=np.float64)
    q = np.asarray(qt, dtype=np.float64)[:, :, lanes]
    logits = np.concatenate((key, key), axis=1).transpose(0, 2, 1) @ q
    delta = q0 + lanes[None, :] // G - np.arange(start, stop)[:, None]
    assert (
        np.sum((delta >= 0) & (delta < W), axis=0) == np.minimum(W, q0 + lanes // G + 1)
    ).all()
    rounded = bf(logits)
    argument = bf(bf(np.log(2.0)) * rounded)
    visible = (delta >= 0) & (delta < W)
    weights = np.where(visible, bf(np.exp(argument)), 0.0)
    out = (value @ weights) / weights.sum(axis=1, keepdims=True)
    errors = [compare(out, x[:, :, lanes])[2] for x in results]
    return len(lanes) * H, errors


def main():
    cfg = config()
    assert schedule.use_swa_page_phase(cfg)
    print(cfg.block, cfg.acct_scratch_shape, flush=True)

    prefix = [4096, 4352, 4608, 4864, 4351, 256, 4352, 4608, 4864]
    lengths = [1024] * 4 + [257, 129, 1, 255, 511]
    parent, patch_grid = [
        schedules(cfg, lengths, prefix, active) for active in (False, True)
    ]
    assert parent.keys() == patch_grid.keys()
    step = tile_op(cfg)
    for seed in range(5):
        rng = np.random.default_rng(12031 + seed)
        for i, (ctx, n) in enumerate(zip(prefix, lengths)):
            kv = jnp.asarray(
                rng.standard_normal((2, H, D, ctx + n + BK), dtype=np.float32), KTYPE
            )
            for j in range((n + BQ - 1) // BQ):
                q = jnp.asarray(
                    rng.standard_normal((H, BQ, G, D), dtype=np.float32), QTYPE
                )
                qt = prepare(q, cfg)
                q0 = ctx + j * BQ
                rows = min(n - j * BQ, BQ)
                a, c = run_tile(cfg, step, qt, kv, q0, parent[i, j], rows)
                b, d = run_tile(cfg, step, qt, kv, q0, patch_grid[i, j], rows)
                metrics = [compare(x, y) for x, y in zip(a, b)]
                ref = dense_for(qt, kv, q0, rows)
                valid = [compare(ref, t[0]) for t in (a, b)]
                assert all(np.isfinite(val) for vs in valid for val in vs)
                assert max(x[2] for x in valid) < 1e-5
                samples, direct = direct_rows(qt, kv, q0, rows, [a[0], b[0], ref])
                assert all(np.isfinite(x) for x in direct)
                if parent[i, j] == patch_grid[i, j]:
                    assert metrics[0][0] == 0
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            i=i,
                            ctx=ctx,
                            j=j,
                            n=rows,
                            count=rows * G * D * H,
                            old=c,
                            new=d,
                            diff=metrics,
                            oracle=valid,
                            row_checks=samples,
                            direct=direct,
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    with defs["_mock_tpu7x"]():
        main()
