"""Directly compare Pallas dense and trimmed boundary tiles at full width on CPU."""

from types import SimpleNamespace as NS
import sys
import csv
import numpy as np
import jax
import jax.numpy as j
from jax.experimental import pallas as pl
from sglang_tpu.attention.pallas.batched_rpa import transposed as tr


def config(b, w, heads=8, hd=64, h=2):
    return NS(
        model=NS(num_kv_heads=h, sliding_window=w, mask_value=-1e30),
        serve=NS(
            no_max=True,
            skip_pad_q=True,
            skip_pad_q_group=256,
            skip_full_tile_mask=True,
            kv_cache_row0=0,
            page_size=256,
        ),
        aligned_num_q_heads_per_kv_head=heads,
        aligned_kv_head_dim=hd,
        bkv_sz=1024,
        bq_c_sz=32,
        bq_sz=b,
        acct_scratch_shape=(h, hd + 16, b * heads),
    )


def call(c, rel):
    def run(k, v, q, r, carry, out):
        out[...] = carry[...]
        if rel is None:
            tr.tile(
                0,
                k[...],
                v[...],
                None,
                None,
                out,
                q,
                processed_q_len=j.maximum(0, r[0]),
                processed_kv_len=j.maximum(0, -r[0]),
                apply_mask=True,
                cfgs=c,
            )
        else:
            tr.tile_tri(k[...], v[...], out, q, rel=rel, cfgs=c)

    return pl.pallas_call(
        run,
        out_shape=jax.ShapeDtypeStruct(c.acct_scratch_shape, j.float32),
        interpret=True,
    )


def data(c, seed, factor):
    rng = np.random.default_rng(seed)
    h, rows, cols = c.acct_scratch_shape
    d = c.aligned_kv_head_dim

    def narrow(sh, scale):
        return j.asarray(
            rng.normal(size=sh).astype("float32") * scale, dtype=j.float8_e4m3fn
        )

    return (
        narrow((1, h, d, c.bkv_sz), factor),
        narrow((1, h, d, c.bkv_sz), 0.9),
        narrow((h, d * 2, cols), factor),
        j.asarray(rng.normal(size=(h, rows, cols)), dtype=j.float32),
    )


def evaluate(b, w, rels, heads, hd, h):
    c = config(b, w, heads=heads, hd=hd, h=h)
    dense = call(c, None)
    for rel in rels:
        tri = call(c, rel)
        for seed, factor in [(31, 0.125), (96, 0.25), (1, 0.5)]:
            k, v, q, carry = data(c, seed, factor)
            args = (k, v, q, j.array([rel], j.int32), carry)
            a = np.asarray(dense(*args))
            d = np.asarray(tri(*args))
            assert np.isfinite(d).all() and np.isfinite(a).all()
            np.testing.assert_array_equal(a.view(np.uint32), d.view(np.uint32))
            high = np.abs(a - d)
            err = high.max()
            relerr = (high / np.maximum(np.abs(a), 1.0)).max()

            def bf(z):
                return np.asarray(j.asarray(z).astype(j.bfloat16))

            bfchanged = (bf(d) != bf(a)).sum()
            inactive = rel + np.arange(b) < 0
            if w:
                inactive |= rel + np.arange(b) >= w + c.bkv_sz - 1
            np.testing.assert_array_equal(
                d[:, :, np.repeat(inactive, heads)],
                np.asarray(carry)[:, :, np.repeat(inactive, heads)],
            )
            yield dict(
                b=b,
                w=w or 0,
                heads=heads,
                kv=h,
                hd=hd,
                rel=rel,
                seed=seed,
                factor=factor,
                elements=d.size,
                different=int(np.sum(d != a)),
                max_abs=float(err),
                max_rel=float(relerr),
                bfchanged=int(bfchanged),
                inactive=int(inactive.sum()),
            )


if __name__ == "__main__":
    b, w, h, d, nh = map(int, sys.argv[1:6])
    rows = evaluate(b, w or None, list(map(int, sys.argv[6:])), h, d, nh)
    out = None
    for r in rows:
        if out is None:
            out = csv.DictWriter(sys.stdout, fieldnames=list(r), lineterminator="\n")
            out.writeheader()
        out.writerow(r)
        sys.stdout.flush()
