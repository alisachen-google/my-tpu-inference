"""Small deterministic route and pressure checks. No traces required."""

import unittest

from route58 import gate, pressure, reroute


def item(worker, t, end=None):
    return ((worker, t, t + 1, end or t + 3, 200_000, 1, 0, t, 0, 0, 0, 782),)


def choice(policy="sticky", reject="primary:load", home=1_200_000):
    return dict(
        key="session",
        policy=policy,
        rejection=reject,
        decision="b",
        sampled_references=(("a", home), ("b", 680_000)),
    )


class RouteChecks(unittest.TestCase):
    def setUp(self):
        self.work = [[item(0, 0)], [item(1, 4), item(1, 8)]]
        self.index = {0: choice("first"), 4: choice("fallback_overloaded"), 8: choice()}

    def test_gate(self):
        self.assertTrue(gate(1_000_000, 500_000, 0))
        self.assertFalse(gate(1_000_000, 500_000, 1))
        self.assertFalse(gate(2_500_000, 2_000_000, 0))
        self.assertFalse(gate(1_000_000, 500_001, 0))

    def test_propagation(self):
        new, stats = reroute(self.work, self.index)
        self.assertEqual(stats["held"], 1)
        self.assertEqual(stats["changed"], 2)
        self.assertEqual(stats["replayed_moves"], 0)
        self.assertEqual([x[0][0] for x in new[0]], [0, 0, 0])
        self.assertEqual(new[1], [])

    def test_controls(self):
        self.assertEqual(reroute(self.work, self.index, fraction=0)[0], self.work)
        for why, home in (
            ("guardrail:waiting", 1_200_000),
            ("primary:load", 2_200_000),
        ):
            self.index[4] = choice("fallback_overloaded", why, home)
            self.assertEqual(reroute(self.work, self.index)[0], self.work)

    def test_independent_choice_ends_sticky_run(self):
        self.index[8] = choice("first")
        self.assertEqual(reroute(self.work, self.index)[0][1], self.work[1][1:])

    def test_time_and_boundaries(self):
        group = [item(0, 0, 3e6), item(0, 1e6 - 1, 2e6), item(0, 2e6 - 1, 4e6)]
        self.assertEqual(pressure([group], 1), dict(excess_row_seconds=2.0, peak=2))
        self.assertEqual(pressure([group], 2)["excess_row_seconds"], 0.0)


if __name__ == "__main__":
    unittest.main()
