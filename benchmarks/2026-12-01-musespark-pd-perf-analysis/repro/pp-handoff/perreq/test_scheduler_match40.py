"""Exercise queue and program matching with synthetic scheduler records."""

import unittest

import numpy as np

from fused_pd29 import HEADER, match
from scheduler_match40 import labels_by_program, samples


class TestDecoderSeconds(unittest.TestCase):
    def test_occupied_minus_preallocated(self):
        line = (
            "2026-12-30 00:01:03 TP0 PID123] Decode batch, #running-req: 3, "
            "#full token: 3000000, full token usage: 0.60, #window_2047 token: 1234, "
            "window_2047 token usage: 0.2, pre-allocated usage: 0.20, #prealloc-req: 10, "
            "#transfer-req: 12, #retracted-req: 0, #queue-req: 2"
        )
        vals = samples(
            [
                line,
                line.replace("TP0", "TP1"),
                line.replace("0.60", "0.15"),
                line.replace("00:01:03", "00:01:63"),
                line.replace("#queue-req", "x"),
            ]
        )
        self.assertEqual(list(vals), [63])
        self.assertEqual(len(vals[63]), 1)
        np.testing.assert_allclose(vals[63][0], [3, 2000000, 0.2, 10, 12, 2])

    def test_inconsistent_program_is_excluded(self):
        seconds = np.repeat(np.arange(11), 40)
        programs = np.where(seconds < 6, 4, 9)
        obs = {i: [(3,), (3,)] for i in range(11)}
        obs[3] = [(4,), (4,)]
        self.assertEqual(labels_by_program(programs, seconds, obs), {9: 3})
        obs[10] = [(3,)]
        self.assertEqual(labels_by_program(programs, seconds, obs), {})

    def test_matching_support_and_no_queue_substitution(self):
        def point(wall, pending):
            row = np.zeros(len(HEADER))
            row[:5] = [30, 3, 450000, 2, 78]
            row[HEADER.index("wall")] = wall
            row[HEADER.index("pend")] = pending
            return row

        arms = [
            [point(5, 1), point(10, 1), point(12, 3)],
            [point(9, 1), point(13, 2)],
        ]
        w, values = match(arms, 1, 4, queue_keys=2)
        self.assertEqual(w, 1)
        self.assertEqual([v["wall"] for v in values], [7.5, 9.0])
        self.assertEqual(match(arms, 1, 4, clock=(0, 30)), (0, []))
        self.assertEqual(match(arms, 4, 5), (0, []))


if __name__ == "__main__":
    unittest.main()
