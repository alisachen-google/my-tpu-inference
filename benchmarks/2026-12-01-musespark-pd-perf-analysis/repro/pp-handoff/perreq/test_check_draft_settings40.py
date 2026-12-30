"""Offline tests with invented paths and no model outputs."""

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from check_draft_settings40 import (
    DRAFT,
    FLAGS_OFF,
    IDENTITY,
    MODEL,
    check,
    no_duplicates,
    reference,
)


def arm(role, width=4):
    p = role == "prefill"
    return dict(
        server_args=dict(
            disaggregation_mode=role,
            tp_size=1 if p else 8,
            pp_size=8 if p else 1,
            speculative_algorithm="DFLASH",
            speculative_draft_model_path=DRAFT,
            speculative_num_draft_tokens=width,
            dtype="bfloat16",
            kv_cache_dtype="fp8_e4m3",
            speculative_draft_attention_backend="pallas_tpu_rpa_v3",
        ),
        runtime_env=dict(
            SGLANG_TPU_DFLASH_FP8_DRAFT="0",
            SGLANG_RAIDEN_DRAFT_DST_TP="8" if p else "0",
            SGLANG_SIMULATE_ACC_LEN="-1",
        ),
    )


class TestSettings(unittest.TestCase):
    def setUp(self):
        self.a = arm("prefill")
        self.b = arm("decode")
        self.curve = {3: 3.06, 7: 4.05}

    def sample(self):
        return check([self.a, self.b], self.curve, 1, "sampled")

    def test_configuration_only(self):
        r = self.sample()
        self.assertEqual(r["eligibility"], "unverified")
        self.assertEqual(r["missing_env_counts"][FLAGS_OFF[2]], 2)
        self.assertEqual(r["proposals"], 3)
        self.assertEqual(r["reference"], 3.06)

    def test_simulation_and_roles(self):
        cfgs = [arm(k, 8) for k in ("prefill", "decode", "decode")]
        for cfg in cfgs:
            cfg["runtime_env"]["SGLANG_SIMULATE_ACC_LEN"] = "4.05"
        self.assertEqual(check(cfgs, self.curve, 2, "simulated")["proposals"], 7)
        for n, mode in [(1, "simulated"), (2, "sampled")]:
            with self.assertRaises(ValueError):
                check(cfgs, self.curve, n, mode)
        cfgs[-1]["runtime_env"]["SGLANG_SIMULATE_ACC_LEN"] = "4.18"
        with self.assertRaises(ValueError):
            check(cfgs, self.curve, 2, "simulated")

    def test_sp_prefill(self):
        self.a["server_args"].update(pp_size=1, tp_size=8)
        with self.assertRaises(ValueError):
            self.sample()
        self.a["runtime_env"].pop("SGLANG_RAIDEN_DRAFT_DST_TP")
        self.assertFalse(self.sample()["pp_layout"])

    def test_scope(self):
        for name, v in (
            ("dtype", "float8"),
            ("speculative_num_draft_tokens", 8),
            ("speculative_algorithm", "MTP"),
            ("speculative_draft_model_path", "Other"),
            ("kv_cache_dtype", "bfloat16"),
            ("speculative_draft_kv_cache_dtype", "fp8_e4m3"),
            ("speculative_draft_model_quantization", "fp8"),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.b = arm("decode")
                self.b["server_args"][name] = v
                self.sample()

    def test_disabled_flags(self):
        for name in FLAGS_OFF + ("SGLANG_DRAFT_MODEL_QUANT",):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.a = arm("prefill")
                self.a["runtime_env"][name] = "1"
                self.sample()
        self.a = arm("prefill")
        del self.a["runtime_env"][FLAGS_OFF[0]]
        with self.assertRaises(ValueError):
            self.sample()

    def test_reference_and_identity_change(self):
        e = dict(engine="sglang", draft=DRAFT)
        for k, v in dict(
            verify="standard",
            draft_sample="probabilistic",
            adaptive=False,
            topology="chain",
        ).items():
            e[k] = dict(value=v, source="documented")
        for k in ("draft_precision", "draft_kv_cache_dtype"):
            e[k] = dict(value=None, source="default")
        e["kv_cache_dtype"] = dict(value="fp8", source="explicit")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / (IDENTITY + ".yaml")).write_text(
                yaml.safe_dump({MODEL: {"thinking_on": self.curve}})
            )

            def write():
                (p / "identities.yaml").write_text(
                    yaml.safe_dump({IDENTITY: {"collection": e}})
                )

            write()
            self.assertEqual(reference(p), self.curve)
            e["draft_kv_cache_dtype"].update(value="fp8", source="explicit")
            write()
            with self.assertRaises(ValueError):
                reference(p)

    def test_duplicate_key(self):
        with self.assertRaises(ValueError):
            json.loads('{"flag":"1","flag":"0"}', object_pairs_hook=no_duplicates)


if __name__ == "__main__":
    unittest.main()
