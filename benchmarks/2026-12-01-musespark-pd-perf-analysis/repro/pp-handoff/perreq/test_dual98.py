"""CPU-only regression tests for the paired prefix pressure replay."""

import unittest

from dual98 import REAL, events, fixture, replay


def item(begin, pages, *, length=None, outputs=1, first=None, end=None):
    n = len(pages) * REAL if length is None else length
    return (
        begin,
        begin + 1 if first is None else first,
        begin + 2 if end is None else end,
        n,
        outputs,
        0,
        pages,
    )


def run(rows, *, full=1024, window=256, keep=False, ps=4):
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=ps)
    )
    high = max((max(r[-1], default=0) for r in rows), default=0)
    return replay(
        ([1] * (high + 1), rows), full * REAL, window * REAL, not keep, ps, 0, True
    )


class TestDualReplay(unittest.TestCase):
    def test_checkpoint_is_the_first_visible_time(self):
        p = list(range(256))
        r = [item(0, p, first=5, end=12), item(1, p, first=6, end=9), item(7, p)]
        s, cost = run(r)
        self.assertEqual(cost, [(0, 256), (1, 256), (2, 8)])
        self.assertNotIn("f_blocked", s)
        self.assertNotIn("w_blocked", s)

    def test_live_window_cannot_be_held(self):
        for n, exp in [(1, 1), (7, 7), (8, 8), (9, 8), (512, 8)]:
            path = list(range(n))
            _, cost = run([item(0, path), item(4, path)])
            self.assertEqual(cost[1][1], exp)

    def test_last_partial_page(self):
        p = list(range(18))
        for offset in (1, 127, 254, 255):
            n = 17 * 256 + offset
            s, c = run([item(0, p, length=n), item(4, p, length=n)])
            self.assertEqual(c[1][1], 18 - (n - 2047) // 256)
            self.assertEqual(s["requests"], 2)

    def test_swa_pressure_can_drop_a_leaf(self):
        p = list(range(256))
        other = list(range(300, 316))
        rows = [item(0, p), item(4, other), item(8, p + list(range(700, 708)))]
        for ps in [4, 256]:
            a, ca = run(rows, window=16, ps=ps)
            b, cb = run(rows, window=16, keep=True, ps=ps)
            self.assertGreater(a["collateral"], 0)
            self.assertEqual(b.get("collateral", 0), 0)
            self.assertEqual(ca[-1][1], 16)
            self.assertEqual(cb[-1][1], 8)

    def test_pressure_on_locked_pages_is_reported(self):
        rows = [item(0, list(range(16)), end=7), item(2, list(range(20, 36)))]
        s, _ = run(rows, full=20, window=8)
        self.assertGreaterEqual(s["f_excess"], 12)
        self.assertGreaterEqual(s["w_excess"], 8)

    def test_zero_output_pages_and_equal_times(self):
        rows = [
            item(2, [9], length=1, first=2, end=2),
            item(2, [10], length=10, first=2, end=2),
        ]
        s, c = run(rows)
        self.assertEqual(c, [(0, 1), (1, 1)])
        self.assertEqual(s["incoming"], 2)

    def test_new_slot_reservation_and_retire_frontiers(self):
        rows = [item(0, list(range(128)), length=4096, outputs=4097)]
        changes = [s for _, _, kind, s in events(rows) if kind == 2]
        self.assertIn(4096 + 241, changes)
        self.assertIn(4096 + 9 * 256, changes)
        self.assertEqual(len(set(changes)), len(changes))
        for g in changes:
            self.assertLessEqual(g, 8192)
            self.assertGreater(g, 4096)

    def test_invalid_geometry(self):
        for f, w in ((0, 8), (14, 4), (16, 0)):
            with self.assertRaises(ValueError):
                run([], full=f, window=w)


if __name__ == "__main__":
    unittest.main()
