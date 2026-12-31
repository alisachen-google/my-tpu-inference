"""Regression coverage for the fixed D order screen."""

from contextlib import ExitStack
import unittest

from pp_window_order import WindowOrder, compare
from test_dual98 import REAL, fixture, item, replay

MODES = ("lru", "stale", "final", "both")


def play(rows, window, ps):
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=ps)
    )
    size = 1 + max((max(r[-1], default=0) for r in rows), default=0)
    group = ([1] * size, rows)
    ref, _ = replay(group, 1024 * REAL, window * REAL, True, ps, 0, True)
    result = compare(group, 1024 * REAL, window * REAL, ps, 0, MODES)
    assert result["lru"] == dict(ref, lower=0, higher=0)
    return result


class WindowRegression(unittest.TestCase):
    def test_bad_mode(self):
        with ExitStack() as stack, self.assertRaises(ValueError):
            WindowOrder("unknown", stack)

    def test_full_and_compressed(self):
        rows = [
            item(0, list(range(32))),
            item(4, list(range(48))),
            item(8, list(range(64))),
            item(12, list(range(96, 112))),
            item(16, list(range(80))),
        ]
        for w in (16, 64):
            a = play(rows, w, 4)
            self.assertEqual(a, play(rows, w, 256))
            for k, r in a.items():
                self.assertNotIn("f_excess", r)
                self.assertNotIn("w_excess", r)
                self.assertEqual(bool(r.get("stale_demotions")), k in ("stale", "both"))
                self.assertEqual(bool(r.get("final_demotions")), k in ("final", "both"))
            if w == 64:
                self.assertTrue(
                    all(v["incoming"] == a["lru"]["incoming"] for v in a.values())
                )

    def test_empty_prefix(self):
        rows = [
            item(2, [9], length=1, first=2, end=2),
            item(3, [10], length=9, first=3, end=3),
        ]
        r = play(rows, 16, 4)
        self.assertTrue(all(v == r["lru"] for v in r.values()))

    def test_held_pages_exceed_budget(self):
        rows = [item(0, list(range(32)), end=9), item(2, list(range(44, 60)))]
        r = play(rows, 8, 4)
        self.assertTrue(all(v["w_excess"] >= 8 for v in r.values()))


if __name__ == "__main__":
    unittest.main()
