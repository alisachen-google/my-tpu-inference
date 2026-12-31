"""Synthetic timings for comparisons within a fixed client stream set."""

import unittest
import numpy as np
from pp_staging_cycles import spans, compare


class SpanTest(unittest.TestCase):
    def setUp(self):
        self.x = np.array(
            [[0, 1 + 0.01 * i, 4, 1000, 10, 8, 1, 1, 9, 7] for i in range(5)]
        )

    def test_gaps(self):
        np.testing.assert_array_equal(spans(self.x), [0] * 5)
        self.x[2:, 1] += 0.000001
        np.testing.assert_array_equal(spans(self.x), [0, 0, 1, 1, 1])

    def test_context_change(self):
        for i in (0, 2, 3, 8, 9):
            y = self.x.copy()
            y[2, i] += 1
            np.testing.assert_array_equal(spans(y), [0, 0, 1, 2, 2])

    def test_nonmonotone(self):
        self.x[1, 1] = self.x[0, 1]
        with self.assertRaises(ValueError):
            spans(self.x)

    def test_one_reference_per_group(self):
        g = np.array([0, 0, 0, 1, 1, 1, 2])
        a = np.array([2, 4, 5, 10, 18, 32, 54.0])[:, None]
        ref = np.array([1, 1, 0, 1, 0, 0, 0], bool)
        n, delta = compare(g, a, ~ref, ref)
        self.assertEqual(n, 2)
        np.testing.assert_array_equal(delta[:, 0], [2, 8, 22])
        with self.assertRaises(ValueError):
            compare(g, a, ref, ref)

    def test_no_controls(self):
        labels = spans(self.x)
        unused = np.zeros(len(labels), bool)
        n, delta = compare(labels, self.x, ~unused, unused)
        self.assertEqual((n, len(delta)), (0, 0))


if __name__ == "__main__":
    unittest.main()
