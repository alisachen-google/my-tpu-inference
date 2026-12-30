"""Client-time interval tests for target exposure and P90."""

import unittest
import numpy as np
from target_exposure79 import partition, evaluate


def row(d, start, rate, seconds=1):
    a = np.zeros(14)
    a[1:4] = [start, start + seconds, d]
    a[12:] = [seconds * rate + 1, rate]
    return a


def cycle(d, start, n, ms):
    return [d, start, n, 1000, ms + 0.5, ms]


class ExposureTest(unittest.TestCase):
    def test_overlap_and_disjoint_workers(self):
        clients = np.array([row(0, 5, 100), row(1, 5, 200)])
        a = np.array(
            [cycle(0, 4.95, 3, 80), cycle(0, 5.98, 4, 60), cycle(1, 5.5, 5, 70)]
        )
        got, n = partition(clients, a, [100, 200, 300])
        self.assertEqual(n, 1)
        np.testing.assert_allclose(
            got,
            [[100, 0, 0, 0.03, 0.02, 0], [200, 0, 0, 0, 0, 0.07], [300, 0, 0, 0, 0, 0]],
        )

    def test_missing_clock(self):
        rows = np.stack([row(0, 0, 10), row(0, 0, 10)])
        rows[1, 2] += 1
        got, n = partition(rows, np.array([cycle(0, 0.1, 2, 20)]), [10, 10, 10])
        self.assertEqual(n, 2)
        np.testing.assert_allclose(got[:, 2], [0.02, 0, 0])

    def test_overlapping_target_rejected(self):
        with self.assertRaises(ValueError):
            partition(
                np.array([row(0, 0, 5)]),
                np.array([cycle(0, 0.2, 4, 15), cycle(0, 0.21, 4, 30)]),
                [5],
            )

    def test_parity(self):
        test = evaluate(np.full(10, 150.0), np.full(10, 0.5), 200)
        self.assertAlmostEqual(test["cut_pct_to_parity"], 50)
        none = evaluate(np.array([50.0]), np.array([0.0]), 100)
        self.assertIsNone(none["cut_pct_to_parity"])


if __name__ == "__main__":
    unittest.main()
