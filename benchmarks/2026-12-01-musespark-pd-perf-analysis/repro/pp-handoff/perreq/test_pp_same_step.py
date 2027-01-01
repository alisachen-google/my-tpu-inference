"""Boundary and independence checks for aggregate stage comparisons."""

import unittest

import numpy as np

from pp_same_step import join, report, steps
from pp_supported_programs import aligned, augment


def step(t=1.0, n=1, k="F", pref=128, fresh=64, bucket=128, duration=1.0):
    return " ".join(
        map(
            str,
            [t, n, fresh, 1, 2, 3, 4, 5, 6, bucket, k, pref] + [duration] * 8 + [2] * 8,
        )
    )


class TestMatch(unittest.TestCase):
    def test_shape_and_half_open_clock(self):
        a = steps(
            [
                step(t=0),
                step(t=1),
                step(t=2),
                step(t=3),
                step(n=2, k="M"),
                step(k="U"),
                step(k="C"),
                step(fresh=63),
                step(pref=32),
                step(bucket=256),
            ],
            1,
            3,
        )
        self.assertEqual(sum(map(len, a.values())), 6)
        b = steps([step(t=2, duration=3.0)], 1, 3)
        for p in join(a, b, 2):
            self.assertEqual(p[0], 0)
        d = report(join(a, b, 2))
        self.assertEqual(d["n"], 1)
        self.assertEqual(d["max_step"], [1, 3, 2])
        self.assertEqual(d["mean_wait"], [2, 2, 0])

    def test_join(self):
        a = steps([step(), step(t=3)], 0, 10)
        b = steps([step(t=4), step(t=2)], 0, 10)
        self.assertEqual(report(join(a, b, 0)), {"n": 0})
        self.assertEqual(len(join(a, b, 1)), 2)
        with self.assertRaises(ValueError):
            join(a, b, -1)

    def test_errors(self):
        for line in (
            "invalid",
            step(n=2),
            step(duration=-1),
            step(duration=float("nan")),
            step(pref=-1),
            step(fresh=141),
        ):
            with self.assertRaises(ValueError):
                steps([line], 1, 2)


def series(labels):
    end = np.concatenate(
        [i * 1000000 + np.arange(0, 1000000, 10000) for i in range(len(labels))]
    )
    q = np.array([[k + t, v] for k, v in enumerate(labels) for t in (0.15, 0.85)])
    return np.full(end.shape, 7), end, q


class TestPrograms(unittest.TestCase):
    def test_grid_repeat_never_counts_twice(self):
        self.assertEqual(aligned(*series([3] * 4)), {})
        self.assertEqual(aligned(*series([3] * 5)), {7: 3})

    def test_when_shift_needed(self):
        p, t, q = series([3] * 5)
        q[:, 0] += 0.5
        self.assertEqual(aligned(p, t + 500000, q), {7: 3})

    def test_conflict_rejects(self):
        self.assertEqual(aligned(*series([3] * 8 + [4])), {})
        self.assertEqual(augment({2: 1}, {3: 2}), {2: 1, 3: 2})
        with self.assertRaises(ValueError):
            augment({7: 3}, {7: 4})

    def test_invalid_times(self):
        p, t, q = series([3] * 6)
        with self.assertRaises(ValueError):
            aligned(p, t[::-1], q)
        with self.assertRaises(ValueError):
            aligned(p, t, q[::-1])
