"""Replay row-tiled TP owner grouping on CPU with the real route_tiled table.

Use a trusted checkout, including test_muse_megakernel_config on PYTHONPATH.
Only the final copy out of VMEM is stubbed. All eight logical senders run.
This verifies route invariants and counts work, without simulating wall time.
"""

from collections import Counter
import json
from types import SimpleNamespace
from unittest.mock import patch
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
import numpy as np
from sglang_tpu.megakernels.muse_megakernel.common.plan import (
    tail_p8_enabled,
    tail_p16_enabled,
)
from test_muse_megakernel_config import _megakernel, ops, _KINDS, _FP8_SAL
from sglang_tpu.envs import envs
from sglang_tpu.megakernels.muse_megakernel.decode.tp import (
    tiled_attn as ta,
    tiled_moe as tm,
)
from sglang_tpu.megakernels.muse_megakernel.common.packing import (
    tiled_y_chip_perm,
    y_rank_of_block,
)


def get(n, q=8, *, capture=(), unified=False):
    mk = _megakernel(expert_groups=ops.expert_groups_of(_KINDS, 15))
    mk.max_position = 1048576
    with (
        envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
        envs.SGLANG_TPU_MUSE_MK_DEV_BASE_STEP_MAX_ROWS.override(24),
    ):
        rows = ops.step_rows(n * q, 8, mk.moe_mode)
        return ops.MuseMegakernel.config(
            mk,
            rows=rows,
            q=q,
            n_req=n,
            n_page_entries=n * 4098,
            page_size=256,
            capture=capture,
            unified_kv=unified,
            **_FP8_SAL,
        ).validate()


def runner(c):
    r, rt = c.rows, c.row_tile
    nb = r * 8 // 128

    @jax.jit
    def run(ids, live, me):
        def key(o):
            d = o ^ me
            d2 = jnp.where(((me & 1) == 1) & (d >= 2) & (d <= 5), d ^ 6, d)
            return jnp.where((d2 == 3) | (d2 == 4), d2, 7 - d2)

        S = dict(
            ids_v=jax.new_ref(ids),
            route_v=jax.new_ref(jnp.zeros((4 * nb + 3, 128), jnp.int32)),
            route_sem=jax.new_ref(jnp.zeros((1,), jnp.int32)),
            acc=jax.new_ref(jnp.zeros((8, 256), jnp.float32)),
            route_s=None,
        )
        k = SimpleNamespace(
            K=8,
            NBR=nb,
            NT=r // rt,
            R=r,
            RT=rt,
            S=S,
            bf16=jnp.bfloat16,
            c=c,
            f32=jnp.float32,
            me=me,
            n_live=live,
            rows_of=lambda t: pl.ds(t * rt, rt),
            stream_pair_y=False,
            use_pair_y=False,
            y_block=True,
            y_owner_key=key,
        )
        with patch.object(
            ta.pltpu,
            "make_async_copy",
            lambda *args: SimpleNamespace(start=lambda: None),
        ):
            ta.route_tiled(k, async_dma=True)
        return S["route_v"][...]

    return run


def peers_for(me):
    ans = []
    for g in range(8):
        d = g if g in (3, 4) else 7 - g
        ans.append(me ^ (d ^ 6 if me & 1 and 2 <= d <= 5 else d))
    assert sorted(ans) == list(range(8)) and ans[6:] == [me ^ 1, me]
    return ans


def check(c, keys, raw, live, me, pairs, groups):
    nb = c.rows * 8 // 128
    n = int(raw[4 * nb, 0])
    exp, cnt, off, perm = raw[: 4 * nb].reshape(4, -1)
    exp, cnt, off = exp[:n], cnt[:n], off[:n]
    perm = perm[: live * 8]
    assert sorted(perm) == list(range(live * 8))
    assert len(np.unique(exp)) == n and np.all(cnt > 0)
    ref = np.bincount(keys[:live].reshape(-1), minlength=256)
    assert np.array_equal(ref[exp], cnt) and cnt.sum() == live * 8
    assert np.array_equal(np.cumsum(cnt) - cnt, off)
    assert np.array_equal(np.repeat(exp, cnt), keys.reshape(-1)[perm])
    peers = peers_for(me)
    owners = np.array(
        [
            y_rank_of_block(i // c.rows_per_dev, tiled_y_chip_perm(c))
            for i in range(live)
        ],
        dtype="i",
    )
    rank_in_order = np.argsort(peers)
    earliest = np.full(256, 9, dtype="i")
    np.minimum.at(
        earliest, keys[:live].reshape(-1), np.repeat(rank_in_order[owners], 8)
    )
    group_id = (
        np.maximum(earliest[exp] // 2, earliest[exp] - pairs)
        if pairs
        else earliest[exp]
    )
    # Recompute the stable key independently of the device table.
    sub = (cnt > 4).astype("i") + (cnt > 8)
    if tail_p16_enabled(c) and c.rows > 64:
        sub = sub + (cnt > 16)
    assert np.array_equal(np.lexsort((exp, sub, group_id)), np.arange(n))
    status = Counter()
    ready = np.zeros(256, dtype=bool)
    sent = []
    lo = 0
    for g, send_keys in enumerate(groups):
        end = int(raw[4 * nb + 1, g])
        mid = int(raw[4 * nb + 2, g])
        assert 0 <= lo <= mid <= end <= n
        assert (
            np.all(group_id[lo:end] == g)
            and np.all(cnt[lo:mid] <= 4)
            and np.all(cnt[mid:end] > 4)
        )
        ready[exp[lo:end]] = True
        status["groups"] += 1
        status["empty"] += int(lo == end)
        status["only_few_even"] += int(lo < mid and mid == end and (mid - lo) % 2 == 0)
        status["only_few_odd"] += int(lo < mid and mid == end and (mid - lo) % 2)
        status["no_tail"] += int(mid == end and (mid - lo) % 2 == 0)
        status["one_tail"] += int(end - lo - 2 * ((mid - lo) // 2) == 1)
        status["one_pair"] += int(2 <= mid - lo < 4)
        status["starts"] += int(mid - lo >= 2)
        status["single"] += int(end - lo == 1)
        status["two_largest"] += int(np.count_nonzero(cnt[mid:end] > 8) >= 2)
        status["only_gt8"] += int(lo == mid and end > lo and cnt[lo] > 8)
        status["p4_duration"] += (mid - lo) // 2
        # Simulate the exact loop predicate and the post-pair test,
        # including checking i == end when the final pair exhausts the owner.
        at = lo + 2 * ((mid - lo) // 2)
        old = at
        while old + 1 < end and max(cnt[old], cnt[old + 1]) <= 8:
            old += 2
        if at < end:

            def read(field, idx):
                assert field == "ex_cnt"
                assert lo <= int(idx) < end
                status["predicate_reads"] += 1
                return cnt[int(idx)]

            while tm._can_pair_p8(read, np.int32(at), np.int32(end)):
                at += 2
        assert at == old
        for k in send_keys:
            owner = peers[k]
            needed = keys[:live][owners == owner]
            if not needed.size:
                continue
            assert np.all(ready[needed])
            status["empty_send"] += int(lo == end)
            status["no_tail_send"] += int(mid == end and (mid - lo) % 2 == 0)
            sent.append(owner)
            status["send_ready_sum"] += end
            status["send_count"] += 1
            if k == 6:
                status["partner_ready"] = end
        few = mid - lo
        tail = int(np.count_nonzero(cnt[mid:end] <= 8)) + (few % 2)
        status["pairs4"] += few // 2
        status["runs4"] += int(few >= 2)
        status["pairs8"] += tail // 2
        status["single8"] += tail % 2
        status["busy"] += int(np.count_nonzero(cnt[mid:end] > 8))
        lo = end
    assert lo == n and sent == [p for p in peers[:-1] if p in owners]
    assert (
        2 * (status["pairs4"] + status["pairs8"]) + status["single8"] + status["busy"]
        == n
    )
    status["experts"] = n
    status["slots"] = live * 8
    status["tables"] = 1
    return status


def main():
    totals = {}
    for n, q in [
        (4, 8),
        (5, 8),
        (6, 8),
        (7, 8),
        (8, 8),
        (7, 4),
        (9, 4),
        (13, 4),
        (10, 8),
        (12, 8),
        (16, 8),
    ]:
        c = get(n, q)
        assert tail_p8_enabled(c)
        run = runner(c)
        groups = [[g] for g in range(7)] + [[]]
        rng = np.random.default_rng(112 + n * 16 + q)
        s = rng.gumbel(size=(c.rows, 256))
        rows = [
            s.argsort(1)[:, :8],
            (s + np.log1p(np.arange(256)) * 1.25).argsort(1)[:, :8],
            np.tile(np.arange(8), (c.rows, 1)),
            np.arange(c.rows * 8).reshape(-1, 8) % 256,
            np.vstack([np.arange(8), s[1:, :24].argsort(1)[:, :8]]),
        ]
        rc = c.rows_per_dev
        visited = sorted(
            {0, 1, rc - 1, rc, rc + 1, n * q - 1, n * q, *range(2 * rc, n * q, rc)}
        )
        out = Counter()
        for i, keys in enumerate(rows):
            keys = keys.astype("i")
            for live in visited:
                for me in range(8):
                    raw = np.asarray(run(keys, np.int32(live), np.int32(me)))
                    res = check(c, keys, raw, live, me, 0, groups)
                    name = f"{n}x{q}." + ("full" if live == n * q else "partial")
                    totals.setdefault(name, Counter()).update(res)
                    out.update(res)
        print(
            n,
            q,
            out["tables"],
            out["experts"],
            out["slots"],
            out["send_count"],
            flush=True,
        )
    print(json.dumps(totals, sort_keys=True))


if __name__ == "__main__":
    main()
