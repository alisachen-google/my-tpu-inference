"""Brute-force the optional-slot optimum in short synthetic traces."""

import random
import unittest

from opportunity102 import arrange, minimum_loss, one, resident_all


def brute(room, gaps):
    pages = [(a, b) for a, b, m in gaps for _ in range(m)]
    best = 0
    for mask in range(1 << len(pages)):
        if mask.bit_count() <= best:
            continue
        if all(
            sum(a <= i < b and bool(mask & (1 << j)) for j, (a, b) in enumerate(pages))
            <= limit
            for i, limit in enumerate(room)
        ):
            best = mask.bit_count()
    return len(pages) - best


class TestSlots(unittest.TestCase):
    def test_brute_force(self):
        r = random.Random(9927)
        for iteration in range(320):
            n = r.randint(2, 9)
            cap = [r.randint(0, 6) for i in range(n)]
            groups = [
                (*sorted(r.sample(range(n), 2)), r.randint(1, 2))
                for _ in range(r.randint(1, 5))
            ]
            with self.subTest(trial=iteration):
                self.assertEqual(minimum_loss(cap, groups), brute(cap, groups))
                peak = resident_all([0] * n, groups)
                self.assertEqual(minimum_loss([peak] * n, groups), 0)
                self.assertGreater(minimum_loss([peak - 1] * n, groups), 0)

    def test_overlap_forced_pending_and_cold(self):
        sizes = [12, 8]
        group = (
            sizes,
            [
                (0, 3, 6, 20 * 256, 1, 20, [0, 1]),
                (2, 4, 7, 20 * 256, 1, 20, [0, 1]),
                (5, 6, 8, 20 * 256, 1, 8, [0, 1]),
                (9, 10, 12, 20 * 256, 1, 8, [0, 1]),
            ],
        )
        n, _, gaps = arrange(group)
        self.assertEqual(n["first"], 12)
        self.assertEqual(n["pending"], 12)
        self.assertEqual(n["optional"], 12)
        self.assertEqual(n["shared"], 12)
        self.assertEqual(n["forced"], 32)
        self.assertEqual(len(gaps), 1)
        self.assertEqual(one(group, [40 * 256])[str(40 * 256)], 56)

    def test_future_capacity_is_not_free(self):
        group = (
            [24, 8, 24, 8],
            [
                (0, 1, 2, 8192, 1, 32, [0, 1]),
                (3, 4, 5, 8192, 1, 32, [2, 3]),
                (6, 7, 8, 8192, 1, 32, [0, 1]),
            ],
        )
        fact = one(group, [48 * 256, 64 * 256])
        self.assertEqual(fact["active_peak"], 33)
        self.assertEqual(fact["all_peak"], 57)
        self.assertEqual(fact[str(48 * 256)], 81)
        self.assertEqual(fact[str(64 * 256)], 72)


if __name__ == "__main__":
    unittest.main()
