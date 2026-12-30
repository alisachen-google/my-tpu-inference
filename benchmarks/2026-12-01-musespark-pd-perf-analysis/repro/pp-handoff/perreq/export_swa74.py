"""Verify export of head-group SWA and global attention for two PP row buckets."""

from collections import Counter
from unittest.mock import patch
import runpy
import jax
import jax.numpy as jnp

defs = runpy.run_path(
    "test/registered/unit/hardware_backend/tpu/test_muse_megakernel_config.py"
)
from sglang_tpu.megakernels.muse_megakernel.prefill.pp import rpa
from sglang_tpu.attention.pallas.batched_rpa import schedule

S = jax.ShapeDtypeStruct
for tokens in (1024, 8192):
    for sliding, head0 in ((2048, 0), (2048, 28), (None, 0)):
        seen = Counter()
        original = getattr(schedule, "use_swa_page_phase", None)

        def observe(cfg):
            active = original(cfg)
            seen[(active, cfg.bq_sz, cfg.bkv_sz, cfg.serve.kv_cache_row0)] += 1
            return active

        def run(*args):
            return rpa.rpa_group(
                *args,
                head0=head0,
                num_q_heads=16,
                sm_scale=64**-0.5,
                sliding_window=sliding,
                blocks=(512 if sliding else 1024, 1024),
                skip_zero_roll_stitch=True,
                out_head_norm_eps=1e-5,
            )

        with (
            defs["_mock_tpu7x"](),
            patch.object(schedule, "use_swa_page_phase", observe, create=True),
        ):
            exp = jax.export.export(jax.jit(run), platforms=("tpu",))(
                S((2, tokens, 4, 2, 128), jnp.bfloat16),
                S((4, 16, 4, tokens), jnp.float8_e4m3fn),
                S((4096, 32, 16, 4, 256), jnp.float8_e4m3fn),
                S((16,), jnp.int32),
                S((16 * 4096,), jnp.int32),
                S((17,), jnp.int32),
                S((3,), jnp.int32),
            )
            ir = exp.mlir_module()
            assert "custom_call" in ir
            if original:
                assert set(seen) == {
                    (sliding is not None, 512 if sliding else 1024, 1024, head0)
                }
                assert sum(seen.values()) >= 2
            print(tokens, sliding, head0, dict(seen), len(ir), flush=True)
