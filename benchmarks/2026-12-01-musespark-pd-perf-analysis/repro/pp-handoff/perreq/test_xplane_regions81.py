"""Verify nested expert and attention classification on synthetic XSpace."""

import unittest
from test_xplane_step43 import space, XSpace

if XSpace is not None:
    from xplane_regions81 import breakdown, measure, span


def fixture():
    x = space()
    for p in x.planes:
        line = p.lines.add(name="XLA TraceMe", timestamp_ns=999)
        for mid, name in enumerate(("attention", "moe", "experts", "ex_p4"), start=4):
            p.event_metadata[mid].name = name
        for step in range(3):
            for layer in range(8):
                t = 1000 + step * 50000000 + layer * 1000000
                for mid, off, ps in (
                    (4, 0, 200000),
                    (5, 200000, 750000),
                    (6, 250000, 680000),
                    (7, 270000, 60000),
                ):
                    line.events.add(metadata_id=mid, offset_ps=t + off, duration_ps=ps)
    return x


@unittest.skipIf(XSpace is None, "Generate xplane_pb2 first")
class RegionTest(unittest.TestCase):
    def test_missing(self):
        self.assertFalse(measure(space())["measured"])
        f = fixture()
        del f.planes[1].lines[2].events[2]
        self.assertFalse(measure(f)["measured"])

    def test_nested(self):
        q = measure(fixture())
        self.assertTrue(q["measured"])
        us = q["middle"]["us"]
        self.assertEqual(
            us,
            dict(
                kernel=12.0,
                attention=1.6,
                moe=6.0,
                experts=5.44,
                moe_other=0.56,
                residual=4.4,
                expert_p4=0.48,
            ),
        )
        self.assertEqual(len(q["middle"]["layers"]), 8)
        self.assertEqual([r["us"]["kernel"] for r in q["slow"]], [12.0, 11.0, 12.0])

    def test_nesting(self):
        f = fixture()
        f.planes[0].lines[2].events[2].duration_ps = 740000
        with self.assertRaisesRegex(ValueError, "nested"):
            measure(f)

    def test_window(self):
        self.assertEqual(span([(1, 4), (3, 7), (5, 6), (8, 9)]), 7)
        with self.assertRaisesRegex(ValueError, "crosses"):
            breakdown((3, 7), [(2, 4, "moe")], 1)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            breakdown(
                (0, 9), [(1, 5, "attention"), (4, 8, "moe"), (5, 6, "experts")], 1
            )


if __name__ == "__main__":
    unittest.main()
