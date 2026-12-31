"""Small, synthetic invariants for matching and paired resampling."""

import unittest
from types import SimpleNamespace
import numpy as np

from pp_matched_landing import Landing, link, compare


def row(prompt=1023):
    return SimpleNamespace(
        start=42.1, end=50.1, prompt=prompt, output=10, new=127, ttft=0.9
    )


class LandTest(unittest.TestCase):
    def test_tail_and_no_hit(self):
        t = row()
        self.assertEqual(
            link(t, 3, (3, 43, 512, 2), 256), Landing(1023, 10, 512, 512, 896, 384, 0.9)
        )
        self.assertEqual(link(t, 3, None, 256).received, 1024)
        self.assertEqual(link(row(1024), 3, (3, 43, 1024, 0), 256).p_only, 0)

    def test_reject_stale_cross_worker_or_bad_page(self):
        for rec in (
            (3, 43, 256, 1),
            (3, 43, 512, 3),
            (1, 43, 512, 2),
            (3, 43, 257, 3),
            (3, 30, 512, 2),
            (3, 67, 512, 2),
            (3, 43, 0, 4),
        ):
            with self.subTest(rec=rec), self.assertRaises(ValueError):
                link(row(), 3, rec, 256)

    def test_blocked_draws_and_sign(self):
        keys = [("a", 1), ("b", 1), ("b", 2)]
        nohit = {k: link(row(1024), 0, None, 256) for k in keys}
        hit = {k: link(row(1024), 0, (0, 45, 512, 2), 256) for k in keys}
        out = compare(keys, [nohit, hit], 100, 1)
        self.assertEqual(out["up_same_down"], [3, 0, 0])
        self.assertEqual(out["sessions"], 2)
        self.assertEqual(out["candidate_minus_reference_95"], [[-512, 0, 50]] * 2)
        hit[keys[0]] = nohit[keys[0]]
        out = compare(keys, [nohit, hit], 200, 1)
        self.assertEqual(out["held_pct"], [0, 33.3333])
        self.assertEqual(
            out["candidate_minus_reference_95"], [[-512, 0, 0], [0, 0, 50]]
        )
        self.assertEqual(out, compare(keys, [nohit, hit], 200, 1))
        reverse = compare(keys, [hit, nohit], 200, 1)
        np.testing.assert_equal(
            reverse["candidate_minus_reference_95"],
            -np.asarray(out["candidate_minus_reference_95"])[::-1],
        )

    def test_no_match(self):
        with self.assertRaises(ValueError):
            compare([], [], 200, 1)


if __name__ == "__main__":
    unittest.main()
