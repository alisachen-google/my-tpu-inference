"""Synthetic submissions and PP staging consistency checks."""

import unittest

import numpy as np
from pp_draft_submission import hit_count, join, state_at
from pp_staging import Timeline


class SubmissionTest(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[1, 11, 4, 4, 5, 5], [1.011, 10, 4, 4, 8, 1]])
        cube = np.zeros((3, 2, 4), dtype=np.int64)
        cube[:, :, 2] = [[1000000, 999950], [1011000, 1010980], [1021000, 1020980]]
        cube[1, :, :2] = [[1005700, 1010780], [1005800, 1010800]]
        cube[2, :, :2] = [[1019850, 1020500], [1019920, 1020920]]
        f = np.array([[0, 0], [1005500, 1005870], [1018950, 1019000]])
        self.args = [self.x, cube, f, f + 700, np.ones(3, bool)]

    def test_latest_finish(self):
        ts, left, right, common, pending, early = join(*self.args)
        np.testing.assert_array_equal(ts, [1000000, 1011000])
        np.testing.assert_array_equal(right - left, [5000, 1000])
        np.testing.assert_array_equal(common, [4980, 580])
        np.testing.assert_array_equal(pending, [70, 0])
        np.testing.assert_array_equal(early, [False, True])

    def test_missing_cycle(self):
        self.args[-1][1] = False
        with self.assertRaises(ValueError):
            join(*self.args)

    def test_misaligned_cycles(self):
        self.x[0, 0] += 0.001
        with self.assertRaises(AssertionError):
            join(*self.args)

    def test_intersection(self):
        a, b, c, d = np.array([[2, 8], [5, 10], [1, 3], [2, 4]])
        self.assertEqual(hit_count(a, b, c, d, 0), 1)
        self.assertEqual(hit_count(a, b, c, d, 2), 0)
        self.assertEqual(hit_count(a, b, c, d, -1), 1)
        self.assertEqual(hit_count(a, b, c, d, -6), 1)
        self.assertEqual(hit_count(a, b, c[:0], d[:0], 0), 0)

    def test_snapshot(self):
        stage = Timeline(
            2, [(5, 1, 0), (15, 2, 0), (16, 2, 1), (20, 1, 1), (22, 1, 0), (30, 0, 0)]
        )
        used, waiting, age = state_at(stage, 0, np.array([15, 17, 20, 21, 22, 23, 31]))
        np.testing.assert_array_equal(used, [1, 2, 2, 1, 1, 1, 0])
        np.testing.assert_array_equal(waiting, [0, 1, 1, 1, 1, 0, 0])
        np.testing.assert_array_equal(age[3:], [1, 2, 3, 1])
        self.assertGreater(age[2], 60000)
        with self.assertRaises(ValueError):
            state_at(stage, 0, np.array([4]))
        with self.assertRaises(ValueError):
            state_at(Timeline(2, stage.states[:-1]), 0, np.array([32]))


if __name__ == "__main__":
    unittest.main()
