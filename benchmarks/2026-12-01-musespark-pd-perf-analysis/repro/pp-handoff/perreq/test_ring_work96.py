"""Host checks for the KV page count and event alignment."""

import unittest
import numpy as np
from ring_work96 import per_request, table


class PageTest(unittest.TestCase):
    def test_count(self):
        p = np.array(
            [
                0,
                1,
                255,
                256,
                257,
                511,
                512,
                513,
                1023,
                1024,
                1025,
                2047,
                2048,
                2049,
                2559,
                2560,
                2561,
                32768,
                1048575,
            ]
        )
        a, b = per_request(p)

        def fetch(lo, hi, size):
            if hi == lo:
                return 0
            return len(range(lo // size, (hi - 1) // size + 1)) * (size // 256)

        np.testing.assert_array_equal(a, [16 * fetch(0, t, 1024) for t in p])
        np.testing.assert_array_equal(
            b, [46 * fetch(max(0, t - 2047), t, 512) for t in p]
        )
        with self.assertRaises(ValueError):
            per_request(np.array([-1]))
        with self.assertRaises(ValueError):
            per_request(p, page=384)

    def test_live(self):
        # An end and a start at the same time count only the new request.
        a = np.array([[1, 5, 1023, 4], [5, 8, 32, 5], [1, 7, 513, 0], [5, 5, 16, 1]])
        cyc = np.array(
            [
                [1, 2, 0, 0, 0, 0],
                [0, 2, 2, 1536, 0, 1],
                [0, 5, 2, 545, 0, 2],
                [0, 7, 1, 32, 0, 1],
            ]
        )
        rows = table(a, 0, cyc)
        np.testing.assert_array_equal(rows[:, 3], [128, 128, 64])
        np.testing.assert_array_equal(rows[:, 5], [192, 128, 64])
        np.testing.assert_array_equal(rows[:, 4], [368, 276, 92])
        cyc[-1, 3] = 33
        with self.assertRaises(AssertionError):
            table(a, 0, cyc)


if __name__ == "__main__":
    unittest.main()
