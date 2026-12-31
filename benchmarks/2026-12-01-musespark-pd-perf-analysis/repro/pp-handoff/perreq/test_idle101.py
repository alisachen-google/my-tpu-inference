"""Exercise page-time conservation and attribution on shared paths."""

import unittest

from dual98 import REAL, fixture, replay
from idle101 import Idle
from test_occupancy100 import req


def run(rows, full=1024, window=128):
    ps = 4
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=ps)
    )
    group = ([1] * (max(max(r[-1]) for r in rows) + 1), rows)
    obs = Idle(group[0], len(rows))
    args = (group, full * REAL, window * REAL, True, ps, 0, True)
    stats, pairs = replay(*args, placement=obs)
    assert (stats, pairs) == replay(*args)
    return stats, obs.summary()


class TestPageIdle(unittest.TestCase):
    def test_idle_distinct_from_shared_locked(self):
        rows = [
            req(0, 1, 4, 32 * REAL, 1),
            req(2, 3, 5, 32 * REAL, 1),
            req(9, 10, 12, 32 * REAL, 1),
        ]
        _, s = run(rows)
        t = s["t"]
        self.assertEqual(t["hit_protected"], 24)
        self.assertEqual(t["idle_hold"], 24)
        self.assertEqual(t["seconds_hold"], 4 * 24)
        self.assertEqual(t["first"], 24)
        self.assertEqual(t["forced"], 24)
        self.assertEqual(t["hold_within_5"], 24)
        self.assertEqual(t["hold_within_1"], 0)

    def test_pending_and_rebinding(self):
        rows = [req(0, 2, 3, 32 * REAL, 1), req(1, 5, 7, 32 * REAL, 1)]
        _, s = run(rows)
        t = s["t"]
        self.assertEqual(t["pending"], 24)
        self.assertEqual(t["idle_hold"], 0)
        self.assertEqual(t["idle_checkpoint"] + t["idle_rebind"], 32)
        self.assertEqual(s["idle_seconds"], 2 * 32)

    def test_eviction_before_return(self):
        rows = [
            req(0, 1, 2, 32 * REAL, 1),
            req(10, 11, 12, 32 * REAL, 1, seed=80),
            req(40, 41, 42, 32 * REAL, 1),
        ]
        stats, s = run(rows, full=36)
        t = s["t"]
        self.assertEqual(t["first"], 2 * 24)
        self.assertEqual(t["miss_full"], 24)
        self.assertEqual(t["miss_swa"], 0)
        self.assertEqual(t["lost_within_10"], 0)
        self.assertEqual(t["lost_within_30"], 24)
        self.assertEqual(stats["incoming"], 96)

    def test_window_pressure_is_separate(self):
        rows = [
            req(0, 1, 2, 32 * REAL, 1),
            req(10, 11, 12, 32 * REAL, 1, seed=80),
            req(40, 41, 42, 40 * REAL, 1),
        ]
        # The first request's window is outside its own hold limit.
        # Extend the next prompt so all 32 pages can be matched.
        _, s = run(rows, window=16)
        self.assertGreater(s["t"]["miss_swa"], 0)
        self.assertEqual(s["t"]["miss_full"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
