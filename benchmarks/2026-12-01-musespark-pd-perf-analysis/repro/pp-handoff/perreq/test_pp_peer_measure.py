"""Synthetic page geometry and the last-observation cutoff. Run with dual98.py."""

import unittest

from pp_peer_measure import Peer, earlier, page_key


class Probes(unittest.TestCase):
    def test_segmented_keys(self):
        starts = [1, 4, 6, 10]
        self.assertEqual(
            list(page_key(starts, [2, 0], 5, 2).token_ids),
            [6, 6, 7, 7, 8, 8, 9, 9, 1, 1],
        )
        self.assertEqual(list(page_key(starts, [0, 1], 0, 4).token_ids), [])
        self.assertEqual(len(page_key(starts, [1], 2, 4)), 8)

    def test_bad_geometry(self):
        for seg, n, ps in [
            ([0], 4, 1),
            ([0], -1, 1),
            ([0], 2, 0),
            ([-1], 1, 4),
            ([1], 1, 4),
        ]:
            with self.assertRaises(ValueError):
                page_key([1, 4], seg, n, ps)

    def test_probe_ties(self):
        obj = Peer.__new__(Peer)
        self.assertEqual(earlier(8, 7), 7)
        self.assertEqual(earlier(7, 9), 7)
        obj.todo = [(9, 0, 0), (7, 3, 1), (7, 0, 2)]
        seen = []
        obj.query = lambda i, j: seen.append((i, j))
        obj.flush(6)
        self.assertFalse(seen)
        obj.flush(7)
        self.assertEqual(seen, [(0, 2), (3, 1)])
        self.assertEqual(obj.todo, [(9, 0, 0)])
        obj.flush(9)
        self.assertFalse(obj.todo)


if __name__ == "__main__":
    unittest.main()
