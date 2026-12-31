"""Run the actual global and SWA paged-attention loops in generic Pallas CPU interpret mode.

Use a trusted serving checkout. Isolate the ring helpers from its kernel
factory through AST extraction, and call run_attention_requests verbatim.
Synthetic queries and mixed, contiguous and fragmented page layouts. No TPU measurements.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as tpu
from sglang_tpu.megakernels.muse_megakernel.decode.tp import attn
from sglang_tpu.megakernels.muse_megakernel.decode.tp import kernel as mk

FLAGS = (
    "req_geom",
    "ring_at",
    "ring_fp8",
    "kv_ring_ref",
    "ring_words",
    "ring_load",
    "chunk_dst",
    "page_src",
    "start_page",
    "wait_chunk",
    "rows_at",
    "chunk_pages_of",
    "issue_range",
    "kv_prologue",
)


def helpers():
    path = Path(mk.__file__)
    mod = ast.parse(path.read_text())
    (root,) = [
        n
        for n in mod.body
        if isinstance(n, ast.FunctionDef) and n.name == "build_kernel"
    ]
    funcs = []
    for name in FLAGS:
        (fn,) = [
            n
            for n in ast.walk(root)
            if isinstance(n, ast.FunctionDef) and n.name == name
        ]
        funcs.append(fn)
    return compile(ast.Module(body=funcs, type_ignores=[]), str(path), "exec")


class Config(NS):
    def __getattr__(self, key):
        if "base" not in self.__dict__:
            raise AttributeError(key)
        return getattr(self.base, key)


def config(q, dynamic, swa=False):
    return Config(
        n_req=32 // q,
        global_layers=() if swa else ((0, 1) if dynamic else (0,)),
        q_dim=1024,
        kv_dim=128,
        rows=32,
        swa_window_table=False,
        n_swa_groups=1,
        n_layers=2 if dynamic else 1,
        chunk_pages=4,
        kv_ring=32,
        page_size=256,
        kv_ring_fp8=True,
        kv_sal=True,
        kv_sal_fp8=True,
        sal_fp8_dot=2,
        sal_pack=4,
        sal_words=64,
        sal_block=(4, 16, 4, 256),
        kv_dtype=jnp.float8_e4m3fn,
        kv_buf_map=(),
        pages_per_seq=4098,
        n_pages_entries=(32 // q) * 4098,
        max_position=1048576,
        window=2048,
        swa_chunk_pages=2,
        attn_unshifted=True,
        attn_exp2=True,
        attn_col_mask=True,
        packed_attn=True,
        bf16_collectives=True,
        attn_fp8_qk=False,
        attn_scale=0.125,
        row_tile=0,
    )


def swa_metadata(pos, c, q):
    # Per-request SMEM bounds used by the serving kernel, no windowed table.
    lo = pos.reshape(-1, q)[:, 0]
    hi = pos.reshape(-1, q)[:, -1]
    start = np.maximum(lo - c.window + 1, 0) // 512
    last = np.maximum(lo - 1, 0) // 512
    n = np.where(lo > 0, last - start + 1, 0)
    lower = np.clip((np.maximum(hi - c.window + 1, 0) + 511) // 512 - start, 0, n)
    upper = np.clip(lo // 512 - start, lower, n)
    flags = np.where((lower == 1) & (upper == 4), np.where(n == 4, 3, 2), 0)
    fp = np.minimum(start * 2, c.pages_per_seq - 2)
    return np.concatenate(
        [
            start,
            n,
            flags,
            np.arange(c.n_req) * c.pages_per_seq + fp,
            c.pages_per_seq - 2 - fp,
        ]
    ).astype(np.int32)


def extra_config(c, q, batch):
    """Populate scratch and fallback options from the TP unit-test config."""
    import runpy

    from sglang_tpu.megakernels.muse_megakernel.common import packing, scratch

    defs = runpy.run_path(
        "test/registered/unit/hardware_backend/tpu/test_muse_megakernel_config.py"
    )
    with defs["_mock_tpu7x"]():
        cfg = defs["_q4_config"](q, batch)
        extras = dict(scratch.scratch_plan(cfg))
        c.w2_scratch = extras["w2"]
        c.base = cfg
        for key in ("n_req", "n_pages_entries", "rows", "row_tile"):
            setattr(c, key, getattr(cfg, key))
        c.ctx_fields = dict(
            He=cfg.expert_hidden,
            ph=cfg.pool_kv_heads,
            pd=cfg.pool_padded_head_dim,
            yw=packing.y_words(cfg),
        )
        assert cfg.kv_ring_fp8 and cfg.kv_ring == 32 and cfg.attn_scale == c.attn_scale
        assert cfg.rows >= q * batch and not cfg.attn_fp8_qk, (
            cfg.rows,
            cfg.attn_fp8_qk,
        )
        return {
            name: extras[name]
            for name in ("ysend", "attn_psc", "attn_p", "attn_stage")
            if name in extras
        }


def make(q, dynamic, swa, c, extras):
    geo = NS(cp=2, kr=64, is_global=False) if swa else NS(cp=4, kr=32, is_global=True)
    compiled = helpers()
    width = c.rows
    page_layout = "start_kv_page" in (Path(mk.__file__).read_text())
    ring_shape = (
        (c.kv_ring, c.chunk_pages, *c.sal_block)
        if page_layout
        else (c.kv_ring, c.chunk_pages * 2, *c.sal_block[:3], 128)
    )

    def kernel(
        pool,
        queries,
        keys,
        values,
        positions,
        pages,
        meta,
        live,
        result,
        w2,
        ring,
        sems,
        *more,
    ):
        local = {
            "kv_chunk": ring,
            "swa_meta": meta,
            "kv_chunk_sems": sems,
            "w2": w2,
            "attn_buf": result,
            "qn_s": queries,
            "kb_s": keys,
            "vb_s": values,
        }
        local.update(zip(extras, more, strict=True))
        kv = (pool,) * c.n_layers
        ctx = NS(
            S=local,
            c=c,
            R=width,
            q=q,
            hkv=2,
            g=8,
            hd=64,
            ps=c.page_size,
            KV=kv,
            KV_BUFS=(),
            roll_lo=None,
            roll_hi=None,
            pos_ref=positions,
            n_live=live[0] * q,
            psw_ref=pages,
            swa_meta_ok=True,
            swa_group_of=lambda layer: 0,
            per_geom=lambda _, fn: fn(geo),
            pf_ref=pages,
            bf16=jnp.bfloat16,
        )
        if extras:
            import functools

            vars(ctx).update(c.ctx_fields)
            ctx.request_attention_body = functools.partial(
                attn.request_attention_body, ctx
            )
        env = vars(mk).copy()
        env.update(vars(ctx))
        env.update(
            k=ctx,
            gl=set(c.global_layers),
            n_live=ctx.n_live,
            swa_page=lambda sg, j, ent: pages[ent],
        )
        exec(compiled, env)
        for label in FLAGS:
            setattr(ctx, label, env[label])
        layer = jnp.int32(1) if dynamic else 0
        if swa:
            assert (
                c.n_req < 4
                or attn._use_swa_2req(ctx, geo)
                and (q == 8 or attn._use_swa_4req(ctx, geo))
            )
            attn.kv_prologue_step(ctx, False, layer)
        else:
            assert attn._use_global_shallow(ctx, geo) == (c.n_req >= 4)
            ctx.kv_prologue(geo, layer, 0)
        attn.run_attention_requests(ctx, geo, layer, live[0])

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((width, 1024), jnp.float32),
        in_specs=[pl.BlockSpec(memory_space=tpu.HBM)]
        + [pl.BlockSpec() for _ in range(7)],
        scratch_shapes=[
            c.w2_scratch if extras else tpu.VMEM((4, 64, 4096), jnp.uint32),
            tpu.VMEM(ring_shape, c.kv_dtype),
            tpu.SemaphoreType.DMA((geo.kr,)),
            *extras.values(),
        ],
        interpret=True,
    )


def reference(pool, pf, q, k, v, pos, out, c, width, swa):
    """Compare against dense causal FP32 attention on the same FP8 storage."""
    q, k, v, pf, pos = map(np.asarray, (q, k, v, pf, pos))
    pool = np.asarray(pool, dtype=np.float32)
    sims = []
    errors = []
    for j in range(len(out) // width):
        rows = slice(j * width, (j + 1) * width)
        ps = pos[rows]
        lo = int(ps[0])
        first = max(0, lo - c.window + 1) if swa else 0
        a = first // c.page_size
        b = (lo + c.page_size - 1) // c.page_size
        indices = pf[j * c.pages_per_seq + a : j * c.pages_per_seq + b]
        slots = (
            pool[indices]
            .reshape(len(indices), 2, 2, 64, 256)
            .transpose(0, 4, 1, 2, 3)
            .reshape(-1, 2, 2, 64)
        )
        kv = slots[first % 256 : first % 256 + lo - first]
        assert len(kv) == lo - first
        ids = np.arange(first, lo + width)[None, :]
        eligible = ids <= ps[:, None]
        if swa:
            eligible &= ids > ps[:, None] - c.window
        pred = []
        for head in range(2):
            key = np.vstack([kv[:, head, 0], k[rows].reshape(width, 2, 64)[:, head]])
            val = np.vstack([kv[:, head, 1], v[rows].reshape(width, 2, 64)[:, head]])
            ques = q[rows].reshape(width, 2, 8, 64)[:, head].reshape(-1, 64)
            scores = ques @ np.ascontiguousarray(key.T) * c.attn_scale
            prob = np.exp(scores).reshape(width, 8, -1) * eligible[:, None, :]
            prob /= prob.sum(-1, keepdims=True)
            pred.append(prob.reshape(width * 8, -1) @ np.ascontiguousarray(val))
        target = np.concatenate([p.reshape(width, -1) for p in pred], axis=1).ravel()
        actual = out[rows].ravel()
        sims.append(
            np.dot(actual, target) / (np.linalg.norm(actual) * np.linalg.norm(target))
        )
        errors.append(np.linalg.norm(actual - target) / np.linalg.norm(target))
    return f"min_cos={min(sims):.7f} max_relative={max(errors):.6f} cos=" + ",".join(
        f"{x:.5f}" for x in sims
    )


def run(a):
    c = config(a.q, a.dynamic, a.swa)
    extras = extra_config(c, a.q, a.batch) if a.batch else {}
    rng = np.random.default_rng(19696)
    pool = jnp.asarray(rng.normal(0, 0.6, size=(384, *c.sal_block)), dtype=c.kv_dtype)
    q, k, v = [
        jnp.asarray(rng.normal(0, 0.6, size=(c.rows, w)), dtype=jnp.float32)
        for w in [1024, 128, 128]
    ]
    pf = jnp.asarray(rng.integers(0, len(pool), size=c.n_pages_entries, dtype=np.int32))
    if a.layout != "random":
        # Each request has its own 4098-page stride. Make chunk boundaries
        # local to it so alternating requests need no special handling.
        table = np.asarray(pf).copy().reshape((c.n_req, c.pages_per_seq))
        for i, row in enumerate(table):
            chunks = row[: len(row) // 4 * 4].reshape((-1, 4))
            start = (np.arange(len(chunks)) * 7 + 11 * i) % (len(pool) - 3)
            chunks[:] = start[:, None] + np.arange(4)
            if a.layout == "mixed":
                chunks[::5, 1] = chunks[::5, 0]
                chunks[1::7, 2] = 0
                chunks[2::11, 3] = chunks[2::11, 1]
                chunks[3::13, 0] = len(pool) - 1
                chunks[4::17] = 0
                chunks[5::19] = np.arange(len(pool) - 4, len(pool))
        pf = jnp.asarray(table.ravel())
    call = make(a.q, a.dynamic, a.swa, c, extras)
    shapes = [
        [0, 1, 511, 1024],
        [1025, 2047, 4097, 16383],
        [32767, 32768, 32769, 51203],
        [101997, 72553, 8533, 87901],
    ]
    if not a.swa:
        shapes.extend(
            [
                [45055, 45056, 45057, 57345],
                [32768, 122880, 65536, 33792],
                [144384, 131073, 131072, 136191],
                [88329, 129009, 63188, 8704],
                [76665, 2305, 47088, 97285],
            ]
        )
    if a.swa:
        shapes.extend(
            [
                [4096, 8192, 16384, 32768],
                [4119, 8320, 16768, 32768],
                [4096, 8192, 16384, 32768],
                [4650, 8890, 16400, 32932],
            ]
        )
    for i, ps in enumerate(shapes[: a.count]):
        pos = jnp.asarray(
            (np.resize(ps, c.n_req)[:, None] + np.arange(a.q)).ravel(),
            dtype=jnp.int32,
        )
        meta = jnp.asarray(swa_metadata(np.asarray(pos), c, a.q))
        n = c.n_req if i < 6 else max(1, c.n_req - (i - 5))
        live = jnp.asarray([n], dtype=jnp.int32)
        output = np.asarray(call(pool, q, k, v, pos, pf, meta, live))[: n * a.q]
        assert np.isfinite(output).all() and np.max(np.abs(output)) > 0
        if a.reference:
            print(
                "dense",
                i,
                reference(pool, pf, q, k, v, pos, output, c, a.q, a.swa),
                flush=True,
            )
        print(
            i,
            ps,
            output.shape,
            hashlib.sha256(output.tobytes()).hexdigest(),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--layout", choices=["random", "mixed", "contiguous"], default="mixed"
    )
    p.add_argument("--batch", type=int, default=0)
    p.add_argument("--reference", action="store_true")
    p.add_argument("--swa", action="store_true")
    p.add_argument("--dynamic", action="store_true")
    p.add_argument("--q", type=int, choices=[4, 8], default=8)
    p.add_argument("--count", type=int, default=8)
    run(p.parse_args())
