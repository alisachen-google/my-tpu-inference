import unittest

from pp_group_coverage48 import GLOBAL, WINDOW, bounds, shorter, summarize, work


class CoverageTest(unittest.TestCase):
    def test_partial_single_request(self):
        self.assertEqual(work(147, GLOBAL, 256), 256)
        self.assertEqual(work(147, GLOBAL, 64), 192)
        self.assertEqual(work(147, WINDOW, 256), 512)
        self.assertEqual(work(147, WINDOW, 64), 192)
        self.assertEqual(bounds(1024, 1, 147), (True, True))
        self.assertEqual(bounds(1024, 1, 147, 1), (False, False))

    def test_half_tile_and_full_blocks(self):
        for n in (449, 512, 769, 1024, 2048):
            self.assertEqual(bounds(2048, 1, n), (False, False))
        for n in (1, 256, 448, 513, 768, 1025, 1280):
            self.assertEqual(bounds(2048, 1, n), (True, True))
        self.assertEqual(bounds(3072, 2, 2049), (False, False))

    def test_exhaustive_small_pack(self):
        for total in (2, 511, 896, 897, 898, 1024, 1200, 1536, 2048):
            for blocks in ((GLOBAL,), (WINDOW,), (GLOBAL, WINDOW)):
                hits = [
                    shorter(i, blocks) or shorter(total - i, blocks)
                    for i in range(1, total)
                ]
                self.assertEqual(
                    bounds(2048, 2, total, blocks=blocks), (all(hits), any(hits))
                )

    def test_packed_known_and_unknown(self):
        self.assertEqual(bounds(1024, 2, 1024), (False, True))
        self.assertEqual(bounds(1024, 4, 1024), (True, True))
        self.assertEqual(bounds(2048, 2, 2048), (False, True))
        self.assertEqual(bounds(2048, 2, 2048, blocks=(GLOBAL,)), (False, True))

    def test_invalid(self):
        for m in ((1024, 0, 1), (1024, 3, 2), (1024, 17, 500), (1024, 1, 1025)):
            with self.assertRaises(ValueError):
                bounds(*m)
        with self.assertRaises(ValueError):
            list(summarize([]))

    def test_service_shares(self):
        def row(n, tokens, seconds):
            return (1024, n, tokens, 0, 0, seconds, 0)

        data = [row(1, 147, 1), row(2, 1024, 2), row(1, 1024, 1)]
        d = {r["group"]: r for r in summarize(data)}
        self.assertEqual(d["compiled_short"]["steps"], 3)
        self.assertEqual(d["either_certain_all"]["pct_p0_service"], 25)
        self.assertEqual(d["either_possible_all"]["pct_p0_service"], 75)
        self.assertEqual(d["either_certain_single"]["steps"], 1)


if __name__ == "__main__":
    unittest.main()
