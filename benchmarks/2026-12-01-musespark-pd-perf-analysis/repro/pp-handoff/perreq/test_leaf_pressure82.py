"""Leaf replay validation on generated paths and a shared two-turn fixture."""

from collections import deque
import unittest
from leaf_pressure82 import Priority, trial
from output_tail72 import extend, replay, PAGE
from test_output_tail72 import fixture


class LeafPressure(unittest.TestCase):
    def test_compare_baseline(self):
        g, lens = fixture()
        arrivals = [r[0] for r in g[1]]
        a = extend(g, lens)
        for capacity in range(12, 33):
            x = replay(a, capacity * PAGE, "minus", verify=True)
            y = trial(a, arrivals, capacity * PAGE, ("lru", 0), verify=True)
            for field in (
                "incoming",
                "large",
                "victims",
                "overcommit",
                "peak_excess",
                "actual",
            ):
                self.assertEqual(x[field], y[field])

    def test_no_future_candidate(self):
        c = Priority([1, 1], 2, ("visible", 0))
        c.release([0], 1, c.root, 0)
        c.release([1], 1, c.root, 0)
        c.now = 5e6
        c.next[0] = deque([(90e6, 35e6)])
        c.next[1] = deque([(100e6, 56e6)])
        left, right = c.leaves
        self.assertLess(c.key(left), c.key(right))
        c.next[0].append((101e6, 5e6))
        self.assertGreater(c.key(left), c.key(right))
        c.trim()
        self.assertEqual(c.memory, 2)
        c.cap = 1
        c.trim()
        self.assertEqual(list(c.leaves), [left])
        c.validate({})

    def test_reuse_reset(self):
        c = Priority([1, 1], 2, ("prior_hit", 0))
        c.release([0, 1], 2, c.root, 0)
        c.frequency.update([0, 1])
        c.reused.update([0, 1])
        c.cap = 1
        c.trim()
        self.assertFalse(c.reused)
        self.assertFalse(c.frequency)
        c.validate({})

    def test_overcommit_if_everything_locked(self):
        c = Priority([2, 1], 3, ("lru", 0))
        c.release([0], 1, c.root, 0)
        n, m, h = c.admit([0, 1], 1)
        self.assertEqual(h, 2)
        c.cap = 2
        c.trim()
        c.validate({0: (n, m)})
        self.assertEqual(c.stats["overcommit"], 1)
        self.assertEqual(c.stats["peak_excess"], 1)
        self.assertTrue(n.pins)

    def test_hindsight_never_uses_raw_id_order(self):
        c = Priority([3, 3], 6, ("future", 0))
        c.release([0], 1, c.root, 0)
        c.release([1], 1, c.root, 0)
        c.next[0] = deque([(100, 99)])
        c.next[1] = deque([(110, 101)])
        c.cap = 3
        c.trim()
        self.assertEqual([z.label for z in c.leaves], [[0]])
        c.validate({})


if __name__ == "__main__":
    unittest.main()
