"""Schedule checks on synthetic dimensions, independent of serving logs."""

import unittest
from swa_coverage74 import tiles, work, summarize


class Grid(unittest.TestCase):
    def test_exhaustive_small_shapes(self):
        for window in (8, 16, 32):
            for page in (1, 2, 4, 8):
                for bq in (1, 2, 4, 8):
                    for prefix in range(40):
                        for q in (1, 3, 8, 9, 17):
                            sizes = dict(window=window, bq=bq, bkv=8, page=page)
                            old = list(tiles(prefix, q, False, **sizes))
                            new = list(tiles(prefix, q, True, **sizes))
                            self.assertEqual(len(old), len(new))
                            if prefix < window or prefix % page or prefix % 8 == 0:
                                self.assertEqual(old, new)
                            for i, (a, b) in enumerate(zip(old, new)):
                                left = max(0, prefix + i * bq - window + 1)
                                right = prefix + min(q, (i + 1) * bq)
                                self.assertLessEqual(len(b), len(a))
                                self.assertEqual(b[0] % page, 0)
                                for blocks in (a, b):
                                    self.assertEqual(
                                        blocks,
                                        tuple(range(blocks[0], blocks[-1] + 1, 8)),
                                    )
                                    self.assertTrue(blocks[0] <= left < blocks[0] + 8)
                                    self.assertTrue(
                                        blocks[-1] < right <= blocks[-1] + 8
                                    )

    def test_serving_phases(self):
        for offset in (0, 256, 512, 768):
            first, mixed = work(8192 + offset, 8192, False)
            shifted, remain = work(8192 + offset, 8192, True)
            self.assertEqual(shifted, 48)
            self.assertEqual(first, 56 if offset in (256, 768) else 48)
            self.assertEqual(remain, 0)
            self.assertEqual(mixed > 0, offset != 0)

    def test_unknowns(self):
        records = [
            (8192, 1, 8192, 0, 3, 0.1, 2.0),
            (1024, 2, 1024, 65536, 0, 0.1, 2.0),
            (1024, 1, 512, 2816, 0, 0.1, 2.0),
        ]
        d = summarize(records)
        self.assertEqual(d["known"]["steps"], 1)
        self.assertEqual(d["fewer"]["steps"], 1)
        self.assertEqual(d["all"]["steps"], 3)
        self.assertEqual(d["all"]["old"], 4)
        self.assertEqual(d["all"]["new"], 3)


if __name__ == "__main__":
    unittest.main()
