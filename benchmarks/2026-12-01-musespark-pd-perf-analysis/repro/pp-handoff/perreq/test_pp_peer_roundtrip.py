"""Guard the logical FULL interval and timing probe comparisons."""

import unittest

import numpy as np

from pp_peer_roundtrip import early_hits, ranges


class PrefixRoundTrip(unittest.TestCase):
    def test_boundary(self):
        p = np.array([4096, 4352, 4097, 4352, 4352])
        held = np.array([0, 2304, 256, 2048, 2304])
        pull = np.array([4096, 1024, 2304, 2560, 2304])
        hit = np.array([4096, 4352, 2200, 2048, 2304])
        got = ranges(p, held, pull, hit)
        np.testing.assert_equal(got[0], [4096, 0, 2048, 512, 0])
        np.testing.assert_equal(got[1], [4096, 0, 1944, 0, 0])
        np.testing.assert_equal(got[2], [2048, 0, 1792, 0, 0])

    def test_rejects(self):
        a = np.array([4096])
        for b, c, d in (
            (1, 0, 0),
            (0, 1, 0),
            (0, 4096, 4100),
            (0, 4352, 4096),
            (4352, 0, 0),
        ):
            with self.assertRaises(ValueError):
                ranges(a, np.array([b]), np.array([c]), np.array([d]))

    def test_rank(self):
        a = np.zeros((2, 2, 6, 2), int)
        a[0, 1, :, 0] = [1, 0, 3, 1, 2, 1]
        a[1, 0, :, 0] = [4, 3, 5, 1, 6, 3]
        np.testing.assert_equal(
            early_hits(a, np.array([2, 3]), np.array([1, 0])),
            [[0, 0, 2, 0, 1], [1, 0, 2, 0, 3]],
        )
        with self.assertRaises(ValueError):
            early_hits(a, np.array([1, 3]), np.array([1, 0]))


if __name__ == "__main__":
    unittest.main()
