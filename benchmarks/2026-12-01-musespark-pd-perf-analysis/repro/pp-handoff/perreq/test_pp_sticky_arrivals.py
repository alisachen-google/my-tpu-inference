"""Validate partial holds, proxy boundaries, and the one-to-one replay join."""

from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest

from pp_sticky_arrivals import overlap, parts, summary
from pp_d_miss_link import PARTS, AGES, records


class TestArrivals(unittest.TestCase):
    def test_trace_overlap(self):
        a = {"h": [(1, 9), (3, 8)], "in": 1024}
        b = {"h": [(1, 9), (4, 8)], "in": 2048}
        self.assertEqual(overlap(a, b, 2048, 2048), 512)
        self.assertEqual(overlap(a, b, 2048, 256), 0)
        self.assertIsNone(overlap(a, {}, 1, 1))
        self.assertRaises(ValueError, overlap, a, b, -1, 256)

    def test_conservation(self):
        for held in range(0, 1025, 256):
            for cached in [0, 1, 278, 700, 1060]:
                land = SimpleNamespace(
                    held=held, prompt=1060, p_cached=cached, received=1280 - held
                )
                for guess in (0, 256, 512, 768, 1024, None):
                    f = parts(land, guess)
                    self.assertEqual(sum(f.values()), 1280 - held)
                    self.assertGreaterEqual(min(f.values()), 0)
                    if guess is not None:
                        self.assertEqual(
                            f["p_and_source"],
                            max(0, min(guess, cached // 256 * 256) - held),
                        )
        land.received += 1
        self.assertRaises(ValueError, parts, land, 0)
        self.assertRaises(ValueError, parts, land, 0, 0)

    def test_age_does_not_stand_for_eviction(self):
        v = SimpleNamespace(
            held=0, prompt=70000, p_cached=65536, received=70144, ttft=1
        )
        z = summary(
            [(v, parts(v, 65536), 65536, 120, 1), (v, parts(v, None), None, None, 0)]
        )
        self.assertEqual(z["large"]["n"], 2)
        self.assertEqual(z["both_large"]["n"], 1)
        self.assertEqual(z["age_ge120"]["p_and_source"], 65536)
        self.assertEqual(z["no_prior"]["unclassified"], 70144)

    def test_replay_coverage_and_failures(self):
        def worker(rows):
            return json.dumps(
                dict(
                    stats=dict(requests=len(rows)),
                    labels=["total", *PARTS, *AGES],
                    rows=[r + [0] * len(AGES) for r in rows],
                )
            )

        row = [1, 2, 3, 1024, 4, 4, [1, 2, 3, 4]]
        seq = [(None, [row]), (None, [])]
        good = [3, 1, 0, 2, 0, 0, 0]
        a = "REPLAY 0 " + worker([good]) + "\n"
        b = "REPLAY 1 " + worker([]) + "\n"
        with tempfile.TemporaryDirectory() as d:
            f = Path(d, "input")
            f.write_text(b + "noise\n" + a)
            actual, model = records(f, seq)[0, 3, 1024, 4]
            self.assertEqual((actual, model["total"]), (4, 3))
            for s in (
                a,
                b,
                a + a + b,
                b + "REPLAY 0 " + worker([[4, *good[1:]]]),
                b + "REPLAY 0 " + worker([[3, -1, 2, 2, 0, 0, 0]]),
            ):
                f.write_text(s)
                self.assertRaises(ValueError, records, f, seq)
            f.write_text(b + "REPLAY 0 " + worker([good, good]))
            self.assertRaises(ValueError, records, f, [(None, [row, row]), (None, [])])


if __name__ == "__main__":
    unittest.main()
