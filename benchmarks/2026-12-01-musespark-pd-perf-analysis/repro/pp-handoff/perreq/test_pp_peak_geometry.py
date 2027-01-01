"""Regression tests for the private trace joins and geometry-constrained replay."""

import random
import unittest

import numpy as np
from pp_peak_work import distribute, spans

from pp_window_geometry import geometry, solve


def request(**kw):
    return dict(
        dict(
            p=8192,
            pc=0,
            at=500,
            start=490,
            ft=515,
            end=550,
            h=((5, 96),),
            session="A",
            scale=1.0,
            held=0,
            fk=0,
            offer=0,
            boot=0,
        ),
        **kw,
    )


class TestSteps(unittest.TestCase):
    def test_disjoint_evidence_and_age(self):
        a = request(pc=256, held=1024, fk=2048, offer=3072, boot=1536)
        b = request(start=230, ft=234, end=380)
        c = request(start=450, ft=499, end=499, h=((5, 12),))
        parts, same = spans(a, [a, b, c], 120, True)
        self.assertEqual(
            parts,
            [
                (256, 1024, "d"),
                (1024, 2048, "full"),
                (2048, 3072, "offer"),
                (3072, 6144, "old"),
                (6144, 8192, "fresh"),
            ],
        )
        self.assertTrue(same)
        self.assertEqual(spans(a, [a, b, c], 121, True)[0][-2][2], "recent")
        self.assertEqual(spans(a, [a, b, c], 120, False)[0][-2][1], 5632)

    def test_incomplete_prior_sibling(self):
        a = request()
        b = request(start=450, at=460)
        self.assertEqual(spans(a, [a, b], 120, True)[0][0], (0, 6144, "flight"))
        b["at"] = 501
        self.assertEqual(spans(a, [a, b], 120, True)[0], [(0, 8192, "fresh")])
        d = request(h=())
        self.assertEqual(spans(d, [d, b], 120, True)[0], [(0, 8192, "no_trace")])

    def test_partial_and_ambiguous_rows(self):
        x = np.array([[0, 2, 896], [0, 1, 512], [0, 1, 256]])
        owners = np.array([[0, 0, 640, 8], [0, 0, 256, 7], [1, 640, 512, 8]])
        out, ctx = distribute(
            x, owners, {8: ([(0, 768, "old"), (768, 1152, "fresh")], True)}
        )
        self.assertEqual(out["unknown"].tolist(), [256, 0, 256])
        self.assertEqual(out["old"].tolist(), [640, 128, 0])
        self.assertEqual(out["old_same"].tolist(), [640, 128, 0])
        self.assertEqual(out["fresh"].tolist(), [0, 384, 0])
        self.assertEqual(ctx["old"].sum(), 768**2 / 2)


class TestGeometry(unittest.TestCase):
    def test_overlapping_and_short(self):
        self.assertEqual(geometry([5], 8), (1, 0, 5))
        self.assertEqual(geometry([72, 95, 100], 8), (3, 1, 21))
        self.assertEqual(solve(23, 2, 2, 16, []), None)
        self.assertEqual(solve(23, 2, 1, 8, []), None)

    def test_reconstruct_feasible_input(self):
        rng = random.Random(418)
        for _ in range(480):
            width = rng.choice([2, 4, 8])
            stride = rng.choice([8, 13, 16, 32])
            end = rng.randint(width, 170)
            # One earlier checkpoint per stride, plus any end in the tail.
            previous = {}
            near = set()
            for i in range(width, end):
                if rng.random() > 0.2:
                    continue
                if i > end - width:
                    near.add(i)
                else:
                    previous[(i - 1) // stride] = i
            exact = sorted([*previous.values(), *near, end])
            target = geometry(exact, width)
            for mode in ["prior", "earliest", "latest"]:
                got = solve(end, *target, [end], mode, width, stride)
                self.assertIsNotNone(got, (end, target, exact, width, stride, mode))
                self.assertEqual(geometry(got, width), target)
                self.assertEqual(got[-1], end)
                far = [(i - 1) // stride for i in got[:-1] if i <= end - width]
                self.assertEqual(far, sorted(set(far)))


if __name__ == "__main__":
    unittest.main()
