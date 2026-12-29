"""Emit a fingerprint of the selected TP8 decode plans on the serving geometry.

Run independently in each source checkout. Compare the complete aggregate
output, including all field names, q and request count. No model weights needed.
"""

import hashlib
from types import SimpleNamespace
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.megakernels.muse_megakernel import ops


def config(q, n):
    g = SimpleNamespace(
        hidden=8192,
        head_dim=64,
        q_heads=16,
        kv_heads=2,
        n_layers=62,
        n_experts=256,
        top_k=8,
        expert_hidden=4096,
        inter_local=512,
        rms_eps=1e-5,
        post_eps=1e-8,
        scale_query_by=5.473,
        attn_scale=0.125,
        router_mult=0.1768,
        route_scale=1.0,
        router_eps=1e-15,
        window=2048,
        global_layers=tuple(range(1, 62, 4)),
    )
    kinds = ("fp8",) + ("fp4",) * 60 + ("fp8",)
    mk = SimpleNamespace(
        geo=g,
        tp_size=8,
        kinds=kinds,
        max_position=1048576,
        chunk_pages=ops._CHUNK_PAGES,
        kv_packed=True,
        expert_groups=ops.expert_groups_of(kinds, 15),
        moe_mode="tp",
    )
    return ops.MuseMegakernel.config(
        mk,
        rows=ops.step_rows(q * n, 8, "tp"),
        q=q,
        n_req=n,
        n_page_entries=n * 4098,
        page_size=256,
        capture=(),
        kv_sal=True,
        kv_sal_fp8=True,
    ).validate()


if __name__ == "__main__":
    with tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256):
        for q in (1, 4, 8):
            for n in range(1, 17):
                cfg = config(q, n)
                keys = tuple(sorted(getattr(cfg, "__struct_fields__", ()))) or tuple(
                    sorted(vars(cfg))
                )
                assert len(keys) > 20
                v = tuple((k, getattr(cfg, k)) for k in keys)
                print(
                    q,
                    n,
                    cfg.rows,
                    len(keys),
                    hashlib.sha256(repr(v).encode()).hexdigest(),
                    flush=True,
                )
