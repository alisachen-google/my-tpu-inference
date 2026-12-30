"""Synthetic fixtures for the filtered sampling trace reader."""

import unittest

from dflash_sampling36 import acceptance, measure


class TestSampling(unittest.TestCase):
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
