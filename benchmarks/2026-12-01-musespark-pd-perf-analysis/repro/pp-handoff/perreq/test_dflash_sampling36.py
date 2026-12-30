"""Synthetic fixtures for the filtered sampling trace reader."""

import unittest

from dflash_sampling36 import acceptance, check_config, measure, timing_span


class TestSampling(unittest.TestCase):

    def test_clock_edges(self):
        name = "dflash_draft_worker_L385_split1_fwd"
        events = [(t, 100, name) for t in (0, 11000, 21000, 71000, 9271000, 10000000)]
        expected = dict(before_first=0.01, first_to_last=9.26, after_last=0.729,
                        longest_gap=9.2, gaps_ge_50ms=9.25)
        self.assertEqual(timing_span(events, 1000, 10000000, "block-step"), expected)
        with self.assertRaises(ValueError):
            timing_span(events, 1000, 10000000, "standard")
        with self.assertRaises(ValueError):
            timing_span(events[::-1], 1000, 10000000, "step")

    def test_fused_step(self):
        events = [
            (150, 14, "dflash_draft_worker_L385_split11_fwd"),
            (164, 3, "spec_ops_L97_split13_fwd"),
            (167, 64, "unquant_L918_split12_fwd"),
            (231, 9, "spec_ops_L947_split88_fwd"),
            (240, 5, "dflash_L1386_split25_fwd"),
            (250, 12, "dflash_draft_worker_L385_split11_fwd"),
        ]
        counts, times = measure(events, 150, 251, "step")
        self.assertEqual(counts, (2, 1, 1))
        self.assertEqual(times, dict(cycle=100, draft_step=14, scatter=3,
                                    target=64, accept=9, write=5, other=5))
        corrected = [(t, d, name.replace("L947_", "L938_")) for t, d, name in events]
        self.assertNotEqual(corrected, events)
        self.assertEqual(measure(corrected, 150, 251, "step"), (counts, times))
        unknown = [(t, d, name.replace("L947_", "L999_")) for t, d, name in events]
        with self.assertRaises(ValueError):
            measure(unknown, 150, 251, "step")
        combined = [(t, dt, n.replace("L947", "L964")) for t, dt, n in events]
        self.assertEqual(measure(combined, 150, 251, "block-step"), (counts, times))
        for route in ("standard", "step", "block"):
            with self.assertRaises(ValueError):
                measure(combined, 150, 251, route)
        for route in ("standard", "block", "block-step"):
            with self.assertRaises(ValueError):
                measure(events, 150, 251, route)
        with self.assertRaises(ValueError):
            measure(events[:1] + events[2:], 150, 251, "step")

    def test_block_route(self):
        events = [
            (10 * i, 8, n + "split1_fwd") for i, n in enumerate((
                "spec_ops_L267_", "unquant_", "dflash2_", "unquant_",
                "spec_ops_L950_", "dflash_L", "spec_ops_L267_",
            ))
        ]
        self.assertEqual(measure(events, 0, 61, "block")[1]["cycle"], 60)
        with self.assertRaises(ValueError):
            measure(events, 0, 61, "standard")

    def test_must_match_decode_config(self):
        a = dict(tp_size=8, speculative_algorithm="DFLASH", speculative_num_draft_tokens=8,
                 kv_cache_dtype="fp8_e4m3")
        e = dict(SGLANG_SIMULATE_ACC_LEN="-1", SGLANG_TPU_DFLASH_FP8_DRAFT="0",
                 SGLANG_TPU_SPEC_BLOCK_VERIFICATION="1")
        config = dict(server_args=a, runtime_env=e)
        check_config(config, 7, "block")
        with self.assertRaises(ValueError):
            check_config(config, 7, "block-step")
        opts = {"SGLANG_TPU_DFLASH_" + k: "1" for k in (
            "DRAFT_MEGAKERNEL", "FUSED_HEAD_TOPK", "FUSED_KV_WRITER",
        )}
        check_config(dict(server_args=a, runtime_env={**e, **opts}), 7, "block-step")
        for route in ("standard", "step"):
            with self.assertRaises(ValueError):
                check_config(config, 7, route)
        for field, value in (("SGLANG_SIMULATE_ACC_LEN", "4.18"),
                             ("SGLANG_TPU_DFLASH_FP8_DRAFT", "1")):
            with self.assertRaises(ValueError):
                check_config(dict(server_args=a, runtime_env={**e, field: value}), 7, "block")
        with self.assertRaises(ValueError):
            check_config(config, 3, "block")
        a["speculative_draft_kv_cache_dtype"] = "bfloat16"
        with self.assertRaises(ValueError):
            check_config(config, 7, "block")

    def test_counter_identity(self):
        scores = dict(total=80, errors=None, stable=True, metrics_count=2,
                      counters=dict(generation_tokens=147180, num_requests=80,
                                    spec_verify_calls=48051),
                      counted=[99049, 48051])
        self.assertEqual(acceptance(scores, 3, 3.06), dict(
            accepted=99049, calls=48051, al=3.0613, ratio=1.0004, in_band=True))
        self.assertFalse(acceptance(scores, 7, 4.05)["in_band"])
        for field, invalid in (("errors", 1), ("stable", False), ("total", 79),
                               ("metrics_count", 1), ("counted", [99050, 48051])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                acceptance({**scores, field: invalid}, 3, 3.06)
        with self.assertRaises(ValueError):
            acceptance(scores, 2, 3.06)

    def test_program_order_and_intervals(self):
        seq = [
            (100, 2, "spec_ops_L267_split55_fwd"),
            (103, 2, "tt_jit_execute_force_strides"),
            (105, 10, "unquant_L918_split19_fwd"),
            (115, 2, "dflash2_L193_split86_fwd"),
            (117, 79, "unquant_L918_split12_fwd"),
            (196, 8, "spec_ops_L933_split88_fwd"),
            (204, 5, "dflash_L1386_split25_fwd"),
            (210, 2, "spec_ops_L267_split55_fwd"),
        ]
        counts, times = measure(seq, 100, 211)
        corrected = [(t, d, name.replace("L933_", "L924_")) for t, d, name in seq]
        self.assertNotEqual(corrected, seq)
        self.assertEqual(measure(corrected, 100, 211, "standard"), (counts, times))
        unknown = [(t, d, name.replace("L933_", "L999_")) for t, d, name in seq]
        with self.assertRaises(ValueError):
            measure(unknown, 100, 211, "standard")
        self.assertEqual(counts, (2, 1, 1))
        self.assertEqual(times, dict(cycle=110, select=2, draft=10, sample=2,
                                     target=79, accept=8, write=5, other=4))
        for changed in (seq[:-1], seq[:2] + seq[3:], seq[1:]):
            with self.assertRaises(ValueError):
                measure(changed, 100, 211)
        with self.assertRaises(ValueError):
            measure(seq, 100, 210)


if __name__ == "__main__":
    unittest.main()
