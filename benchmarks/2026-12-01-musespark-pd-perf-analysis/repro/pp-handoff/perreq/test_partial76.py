"""Synthetic radix leaves with active and adjacent allocations."""

from functools import partial
import unittest

from tree66 import PAGE
from output_tail72 import extend, replay
from test_output_tail72 import fixture
from partial76 import Partial, refine


class TrimTest(unittest.TestCase):
    def test_free_one_page_keep_prefix(self):
        c = Partial([1] * 12, 10, retain_threshold=1, minimum_free=1)
        a, b = list(range(10)), [10, 11]
        parent, private, _ = c.admit(a, 10)
        c.release(a, 10, parent, private)
        bnode, alloc, _ = c.admit(b, 2)
        c.trim({})
        c.validate({0: (bnode, alloc)})
        self.assertEqual(c.read(a, 10)[2], 8)
        self.assertEqual(c.stats["splits"], 1)
        self.assertEqual(c.memory, 10)
        c.release(b, 2, bnode, alloc)
        c.validate({})

    def test_cannot_evict_pinned_prefix(self):
        c = Partial([1] * 12, 10, retain_threshold=1, minimum_free=1)
        a = list(range(10))
        parent, private, _ = c.admit(a, 10)
        c.release(a, 10, parent, private)
        node, alloc, held = c.admit(a[:9] + [10, 11], 9)
        c.trim({})
        self.assertEqual(held, 9)
        self.assertEqual(c.stats["peak_excess"], 1)
        self.assertEqual(c.read(a, 10)[2], 9)
        self.assertEqual(c.stats["splits"], 0)
        c.validate({1: (node, alloc)})

    def test_release_floor(self):
        c = Partial([1] * 16, 12, retain_threshold=4, minimum_free=6)
        a = list(range(12))
        root, private, _ = c.admit(a, 12)
        c.release(a, 12, root, private)
        b, alloc, _ = c.admit([12], 1)
        c.trim({})
        c.validate({0: (b, alloc)})
        self.assertEqual(c.read(a, 12)[2], 6)
        self.assertEqual(c.stats["overshoot"], 5)
        self.assertEqual(c.memory, 7)

    def test_refinement_neutral_without_split(self):
        g, lengths = fixture()
        data = extend(g, lengths)
        for n in (1, 2, 7, 32):
            r = refine(data, n)
            for cap in (16, 19, 32):
                old = replay(data, PAGE * cap, "minus", verify=True)
                new = replay(
                    r,
                    PAGE * cap,
                    "minus",
                    verify=True,
                    factory=partial(Partial, retain_threshold=0, minimum_free=0),
                )
                for k, v in old.items():
                    self.assertEqual(v, new[k])
                self.assertEqual(new["splits"], 0)


if __name__ == "__main__":
    unittest.main()
