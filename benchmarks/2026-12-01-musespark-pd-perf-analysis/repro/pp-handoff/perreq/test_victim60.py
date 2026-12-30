"""Small fixed-time checks for the exclusive victim replay."""

import unittest
from test_retention53 import task
from victim60 import simulate
from retention53 import PAGE, replay


class Victim(unittest.TestCase):
    def test_reused_and_tail(self):
        work = [task(1, range(20)), task(3, range(20, 40)), task(5, range(20))]
        s = simulate(work, PAGE * 20, PAGE * 20)
        self.assertEqual(s["writes"], 40)
        self.assertEqual(s["reads"], 12)
        self.assertEqual(s["hit_requests"], 1)
        self.assertEqual(s["incoming"], 48)
        self.assertEqual(s["hbm_only_incoming"], 60)
        self.assertEqual(s["reads_in_30s"], 12)

    def test_exclusive(self):
        work = [task(1, range(20)), task(4, range(20, 40)), task(140, range(20))]
        s = simulate(work, PAGE * 29, PAGE * 2)
        self.assertEqual(s["reads"], 2)
        self.assertEqual(s["reads_in_120s"], 0)
        self.assertEqual(
            s["incoming"], int(replay(work, PAGE * 31, 0.5, retain=True)[:, 6].sum())
        )
        self.assertEqual(
            s["hbm_only_incoming"],
            int(replay(work, PAGE * 29, 0.5, retain=True)[:, 6].sum()),
        )

    def test_no_host(self):
        work = [task(1, range(20)), task(4, range(20, 40)), task(6, range(20))]
        s = simulate(work, 20 * PAGE, 0)
        self.assertEqual(s["incoming"], 60)
        self.assertEqual(s["writes"] + s["reads"], 0)

    def test_pin_counts(self):
        work = [
            task(1, range(20), finish=9),
            task(2, range(20), finish=8),
            task(4, range(20, 30)),
            task(5, range(20)),
        ]
        s = simulate(work, 30 * PAGE, 20 * PAGE)
        self.assertEqual(s["reads"] + s["writes"] + s["overcommit"], 0)
        self.assertEqual(s["incoming"], 46)

    def test_full_prompt_only(self):
        row, _, n, pick, age = task(1, range(20))
        work = [(row, tuple(range(24)), n, pick, age), task(3, range(24, 48))]
        self.assertEqual(simulate(work, PAGE * 24, PAGE * 32)["writes"], 24)
        self.assertEqual(
            simulate(work, PAGE * 24, PAGE * 32, skip_output=True)["writes"], 20
        )
        with self.assertRaises(ValueError):
            simulate(work, PAGE * 24, PAGE - 1)

    def test_touch_before_admission(self):
        def delayed(x):
            row, *rest = x
            row = list(row)
            row[1] = 5e6
            return (tuple(row), *rest)

        work = [
            task(1, range(20)),
            task(3, range(20, 40)),
            task(7, range(40, 60)),
            delayed(task(10, range(20))),
        ]
        before = simulate(work, 40 * PAGE, 0)
        after = simulate(work, 40 * PAGE, 0, touch_delay=1)
        late = simulate(work, 40 * PAGE, 0, touch_delay=3)
        self.assertEqual(before["incoming"], 80)
        self.assertEqual(after["incoming"], 68)
        self.assertEqual(after["early_pages"], 12)
        self.assertEqual(late["incoming"], 80)
        local = simulate(work, 40 * PAGE, 20 * PAGE)
        self.assertEqual(local["after_one_second"], 12)

    def test_exclusive_tier_matches_combined_capacity(self):
        from random import Random

        rng = Random(71)
        work = []
        for t in range(100):
            start = 32 * rng.randrange(5)
            length = rng.randint(10, 31)
            work.append(task(t, range(start, start + length), finish=t + 1.1))
        for budget in (0, 8, 64):
            actual = simulate(work, PAGE * 64, PAGE * budget)
            self.assertEqual(actual["overcommit"], 0)
            expected = replay(work, PAGE * (64 + budget), 0.5, retain=True)
            self.assertEqual(actual["incoming"], int(expected[:, 6].sum()))
            self.assertEqual(
                actual["incoming"] + actual["reads"], actual["hbm_only_incoming"]
            )

    def test_touch_does_not_pin(self):
        work = [task(1, range(16)), task(5, range(16, 32)), task(9, range(16))]
        row, *rest = work[-1]
        work[-1] = ((row[0], 3e6, *row[2:]), *rest)
        s = simulate(work, 16 * PAGE, 0, touch_delay=0)
        self.assertEqual(s["early_pages"], 8)
        self.assertEqual(s["incoming"], 48)
        self.assertEqual(s["overcommit"], 0)

    def test_backlog_is_cleared_at_admission(self):
        def arriving(t, start):
            row, *rest = task(start, range(16))
            return ((row[0], t * 1e6, *row[2:]), *rest)

        work = [task(1, range(16)), arriving(4, 8), arriving(6, 9), arriving(12, 14)]
        s = simulate(work, 16 * PAGE, 0, touch_delay=0, backlog_only=True)
        self.assertEqual(s["early_checks"], 1)
        self.assertEqual(s["early_hits"], 1)
        self.assertEqual(s["early_pages"], 8)
        self.assertEqual(s["incoming"], 40)
