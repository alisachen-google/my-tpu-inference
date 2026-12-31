import unittest
import numpy as np
from pp_draft_hold_edges import ages


class TestHoldEdges(unittest.TestCase):
    def test_half_open_and_first_slot(self):
        states = np.array([[1, 1], [2, 1], [4, 0], [6, 1], [8, 0]])
        age, solo = ages(states, np.arange(10), 0)
        np.testing.assert_array_equal(age, [-1, 0, 1, 2, -1, -1, 0, 1, -1, -1])
        np.testing.assert_array_equal(solo, age >= 0)

    def test_no_lookahead(self):
        states = np.array([[11, 1], [13, 2], [15, 1], [18, 0], [20, 1]])
        age, solo = ages(states, np.array([9, 11, 12, 13, 15, 16, 17, 18, 20]), 0)
        np.testing.assert_array_equal(age, [-1, 0, 1, -1, -1, -1, -1, -1, 0])
        self.assertFalse(solo.any())
        # A later second lease cannot erase an already assigned draft.
        earlier = ages(states[:1], np.array([9, 11, 12]), 0)[0]
        np.testing.assert_array_equal(earlier, age[:3])

    def test_same_timestamp_and_offset(self):
        states = np.array([[1000001, 1], [1000002, 0], [1000002, 1], [1000004, 0]])
        age, solo = ages(states, np.array([1, 2, 3, 4]), 1)
        np.testing.assert_array_equal(age, [0, 0, 1, -1])
        np.testing.assert_array_equal(solo, [1, 1, 1, 0])

    def test_reject_bad_timelines(self):
        for bad in ([[1, 2]], [[1, 0], [3, 0]], [[1, -1]], [[2, 1], [1, 0]]):
            with self.assertRaises(ValueError):
                ages(np.array(bad), np.array([1]), 0)


if __name__ == "__main__":
    unittest.main()
