"""Credit replay tests for a trace with one deliberately late return."""

import unittest

import numpy as np

from pp_credit_exposure import events, new_ends


def trace():
    v = np.zeros((64, 8, 4))
    for i in range(len(v)):
        for k in range(8):
            prev = v[i - 1, k, 2] if i else 0.0
            upstream = v[i, k - 1, 2] if k else (v[i - 12, -1, 2] if i >= 12 else 0.0)
            start = max(prev, upstream) + 0.001
            if i == 52 and k == 0:
                start = max(start, 2.0)
            done = start + (0.25 if (i, k) == (24, 7) else 0.01)
            v[i, k] = start - 0.0001, start, done, prev
    return v


class TestCredit(unittest.TestCase):
    def test_depth(self):
        v = trace()
        free = np.full(len(v), -np.inf)
        free[52] = 2.0
        base = new_ends(v, free, 12)
        deeper = new_ends(v, free, 13)
        wider = new_ends(v, free, 16)
        self.assertLess(abs(base).max(), 1.0e-8)
        self.assertGreater(deeper[36, 0], 0.005)
        self.assertLess(deeper[35, 0], 1.0e-8)
        self.assertLess(wider[-1, 7], 1.0e-8)
        self.assertTrue((wider >= deeper - 1.0e-8).all())
        pin = v[:, 0, 0]
        self.assertLess(new_ends(v, pin, 16).max(), 0.00011)

    def test_owner_and_unknown(self):
        v = trace()
        x = np.zeros((3, 6))
        a = np.zeros((3, 6))
        a[:, 0] = [0, 2, 4]
        a[:, 2] = v[[0, 2, 4], 0, 0]
        rows = np.zeros((len(v), 3))
        rows[:, 0] = v[:, 0, 0]
        rows[:, 1] = 1
        owners = np.array(
            [
                [0, 0, 128, -1],
                [1, 128, 256, -1],
                [2, 0, 256, 71],
                [3, 256, 128, 71],
                [4, 0, 4, 0],
                [5, 0, 2, 0],
            ]
        )
        ready, boot, credit, _, _ = events(
            v, x, a, {"x": rows, "owners": owners}, np.ones(3, dtype=bool), 0.0
        )
        np.testing.assert_equal(ready[:6], [True, True, True, True, True, False])
        self.assertEqual(boot[5], v[5, 0, 0])
        self.assertTrue(np.isneginf(boot[1]) and np.isneginf(boot[3]))
        # Unknown arrivals stay pinned even if a longer credit would allow work.
        self.assertLess(credit.max(), 0.00011)


if __name__ == "__main__":
    unittest.main()
