import unittest
import numpy as np
from pp_edge_census import PROFILES, area, work


class TestCensus(unittest.TestCase):
    def test_visible(self):
        for kind, (b, w, fixed, extras, _) in PROFILES.items():
            for r in (*fixed, *extras):
                diff = r + np.arange(b)[:, None] - np.arange(1024)
                keep = diff >= 0
                if w:
                    keep &= diff < w
                expected = (
                    keep.reshape(b // 32, 32, 8, 128).any(axis=(1, 3)).sum() * 32 * 128
                )
                with self.subTest(kind=kind, rel=r):
                    self.assertEqual(expected, area(r, b, w))

    def test_schedule(self):
        rows = np.array(
            [
                (0, p, n)
                for p in range(0, 5121, 256)
                for n in (
                    1,
                    127,
                    128,
                    129,
                    255,
                    256,
                    257,
                    511,
                    512,
                    513,
                    767,
                    768,
                    769,
                    1023,
                    1024,
                    1025,
                    1280,
                    1535,
                    1536,
                    1537,
                    1792,
                    2048,
                    4095,
                    4096,
                    8192,
                )
            ]
        )
        for kind, (b, w, old, extra, counts) in PROFILES.items():
            inds, keys, clear, base, changes = work(rows, kind)
            cases = {key: area(key, b, w) for key in (*old, *extra)}
            for c in [0, *counts]:
                got = base - sum(
                    (hits * delta for r, hits, delta in changes[:c]), start=0
                )
                want = []
                for i, (_, p, n) in enumerate(rows):
                    for j in range(0, n, b):
                        q = p + j
                        live = min(n - j, b)
                        total = nk = nclear = 0
                        for k in range(0, p + n, 1024):
                            d0 = q - k - 1023
                            if (w and d0 >= w) or q + live - 1 < k:
                                continue
                            nk += 1
                            if d0 >= 0 and (not w or q + b - 1 - k < w):
                                nclear += 1
                            if live == b and q - k in (*old, *extra[:c]):
                                total += cases[q - k]
                            else:
                                tall = (
                                    (256 if live <= 256 else 512)
                                    if not w and live <= 512
                                    else b
                                )
                                total += tall * 1024
                        want.append((i, nk, nclear, total))
                with self.subTest(kind=kind, count=c):
                    np.testing.assert_array_equal(
                        np.column_stack([inds, keys, clear, got]), np.asarray(want)
                    )

    def test_input(self):
        for p, n in [(1, 32), (1023, 100), (-256, 1), (256, 0)]:
            with self.assertRaises(ValueError):
                work(np.array([(0, p, n)]), "swa")


if __name__ == "__main__":
    unittest.main()
