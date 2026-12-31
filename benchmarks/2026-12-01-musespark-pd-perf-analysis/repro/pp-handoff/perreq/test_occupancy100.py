"""Regression tests for attribution, clipping and byte conservation."""

import math
import unittest

from dual98 import REAL, fixture, replay
from occupancy100 import Timeline


def req(start, first, end, p, o, seed=0):
    n = math.ceil((p + o - 1) / REAL)
    ids = list(range(seed, seed + n))
    return [start * 10**6, first * 10**6, end * 10**6, p, o, 0, ids]


def observed(rows, policy="all", warmup=0, ps=4):
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=ps)
    )
    control = Timeline(policy, warmup=warmup)
    sizes = [1] * (max(max(r[-1]) for r in rows) + 1)
    args = ((sizes, rows), 1024 * REAL, 128 * REAL, True, ps, 0, True)
    s, cost = replay(*args, placement=control)
    if policy == "all":
        assert (s, cost) == replay(*args)
    return control.summary(), cost


class TestTimeline(unittest.TestCase):
    def test_active_reservation(self):
        stats, _ = observed([req(0, 1, 2, 20 * REAL, 1)])
        m = stats["mean"]
        self.assertEqual(stats["elapsed"], 2)
        self.assertEqual(m["prompt"], 20)
        self.assertEqual(m["growth"], 0.5)
        self.assertEqual(m["boundary"], 0)
        self.assertEqual(m["protect"], 10)
        self.assertEqual(m["private"], 10.5)
        self.assertEqual(m["output"] + m["mixed"], 0)

    def test_output_and_mixed_have_separate_lives(self):
        rows = [
            req(0, 1, 3, 20 * REAL + 128, 385),
            req(9, 10, 12, 4 * REAL, 1, seed=90),
        ]
        expected = {"all": (1, 1), "drop_output": (1, 0), "prompt": (0, 0)}
        for policy, (mixed, output) in expected.items():
            with self.subTest(policy=policy):
                summary, _ = observed(rows, policy)
                m = summary["mean"]
                self.assertAlmostEqual(m["prompt"], 21)
                self.assertAlmostEqual(m["mixed"], mixed * 0.75)
                self.assertAlmostEqual(m["output"], output * 0.75)
                self.assertAlmostEqual(m["boundary"], 0.25)
                self.assertEqual(summary["events"]["committed_output"], output)
                self.assertEqual(summary["events"]["committed_mixed"], mixed)
                self.assertAlmostEqual(
                    m["used"], m["private"] + m["protect"] + m["evict"]
                )
                self.assertAlmostEqual(m["free"] + m["used"], summary["cap"])

    def test_aligned_input_has_no_mixed_pages(self):
        rows = [req(0, 1, 2, 32 * REAL, 513), req(5, 6, 7, 5 * REAL, 3, seed=90)]
        summary, _ = observed(rows, warmup=2)
        self.assertAlmostEqual(summary["mean"]["output"], 2)
        self.assertAlmostEqual(summary["mean"]["mixed"], 0)
        self.assertAlmostEqual(summary["elapsed"], 5)

    def test_shared_prompt_one_copy_after_rebind(self):
        rows = [
            req(0, 2, 4, 128 * REAL, 1),
            req(1, 3, 4, 128 * REAL, 1),
            req(6, 7, 9, 128 * REAL, 1),
        ]
        summary, counts = observed(rows, warmup=4)
        self.assertEqual(counts, [(0, 128), (1, 128), (2, 8)])
        # Only eight uncommitted duplicate pages from t=6 to t=7.
        self.assertAlmostEqual(summary["mean"]["prompt"], 128 + 8 / 5)
        self.assertEqual(summary["mean"]["output"], 0)
        self.assertEqual(summary, observed(rows, warmup=4, ps=256)[0])

    def test_incomplete_prompt_released(self):
        rows = [req(0, 1, 2, 7, 5), req(3, 4, 7, 2, 2, seed=1)]
        summary, _ = observed(rows)
        self.assertAlmostEqual(summary["mean"]["boundary"], 6 / 7)
        self.assertAlmostEqual(summary["mean"]["prompt"], 0)
        self.assertAlmostEqual(summary["mean"]["mixed"], 0)
        self.assertAlmostEqual(summary["mean"]["output"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
