"""Exercise page ownership and retention under radix-node pressure."""

import unittest
from output_tail72 import bounds, extend, replay, PAGE
from tree66 import replay as prior


def fixture():
    # One shared long prompt, repeated on the same D. The last prompt
    # page has a single prompt token. New suffixes are unique to a turn.
    p = PAGE * 12 + 1
    o = PAGE * 2
    group = (
        [4, 8, 2, 2],
        [
            (0, 1, 2, 1, 13, 2, 13, [0, 1, 2]),
            (3, 4, 5, 1, 13, 2, 9, [0, 1, 3]),
        ],
    )
    return group, {0: (2, p, o), 3: (5, p, o)}


class Tail(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(bounds(256, 1), (1, 1, 1, 1))
        self.assertEqual(bounds(255, 1), (0, 1, 0, 1))
        self.assertEqual(bounds(255, 2), (0, 1, 1, 1))
        self.assertEqual(bounds(256, 256), (1, 1, 1, 2))
        self.assertEqual(bounds(257, 512), (1, 2, 3, 3))

    def test_full_allocations_in_flight(self):
        raw, lens = fixture()
        data = extend(raw, lens)
        self.assertEqual(lens, {})
        for mode in ("minus", "plus", "mixed", "prompt", "reserved"):
            a = replay(data, 28 * PAGE, mode, verify=True)
            self.assertEqual(a["mixed"], 2)
            self.assertEqual(a["pure_d"], 2)
            self.assertEqual(a["incoming"], 22)
            self.assertEqual(a["held"], 4)
            self.assertFalse(a["overcommit"])
            b = replay(data, 13 * PAGE, mode, verify=True)
            self.assertGreater(b["overcommit"], 0)

    def test_reserved_matches_original(self):
        raw, lens = fixture()
        data = extend(raw, lens)
        for cap in range(12, 31):
            a = prior(raw, cap * PAGE, verify=True)
            b = replay(data, cap * PAGE, "reserved", verify=True)
            for k in (
                "requests",
                "incoming",
                "actual",
                "large",
                "victims",
                "overcommit",
            ):
                self.assertEqual(a[k], b[k])

    def test_unexpected_reuse(self):
        raw, lens = fixture()
        raw[1][1][-1][-1] = 2
        with self.assertRaises(ValueError):
            extend(raw, lens)

    def test_bad_alignment(self):
        raw, lens = fixture()
        lens[0] = (2, PAGE * 10, 1)
        with self.assertRaises(ValueError):
            extend(raw, lens)


if __name__ == "__main__":
    unittest.main()
