"""Small exact timelines to check the slot accounting and capture guards."""

import unittest
from pp_staging import Timeline


def row(first, states, slots=2):
    return f"[10:00 TP0 PID1] [raiden-staging] slots={slots} first={first} states={states}\n"


class TestStaging(unittest.TestCase):
    def test_full_is_not_the_same_as_blocked(self):
        a = Timeline.read(
            [
                row(4, "40:1:1,50:2:0,60:1:0,70:0:0"),
                row(1, "10:1:0,20:2:0,30:2:1"),
                row(1, "11:1:0").replace("TP0", "TP1"),
            ]
        )
        v = a.summary(0, 80)
        self.assertEqual(v["by_held_s"], {0: 20e-6, 1: 30e-6, 2: 30e-6})
        self.assertEqual(v["full_s"], 30e-6)
        self.assertEqual(v["waiting_s"], 20e-6)
        self.assertEqual(v["waiting_full_s"], 10e-6)
        self.assertEqual(v["waiting_below_limit_s"], 10e-6)
        self.assertEqual(v["admitted"], 3)
        self.assertEqual(v["mean_held"], 90 / 80)
        self.assertEqual(v["wait_spans"], 1)
        self.assertEqual(a.summary(35, 45)["waiting_pct"], 100)
        self.assertEqual(a.summary(50, 60)["waiting_s"], 0)
        self.assertEqual(a.summary(70, 72)["admitted"], 0)
        self.assertEqual(a.summary(0, 5)["by_held_s"], {0: 5e-6})

    def test_cancel_and_equal_timestamps(self):
        a = Timeline.read([row(1, "10:1:0,10:1:1,20:1:0,20:0:0")])
        self.assertEqual(a.summary(10, 21)["waiting_below_limit_s"], 10e-6)
        self.assertEqual(a.summary(10, 21)["waiting_full_s"], 0)

    def test_incomplete(self):
        a = Timeline.read([row(1, "10:1:0,20:1:1")])
        self.assertEqual(a.summary(10, 20)["mean_held"], 1)
        with self.assertRaises(ValueError):
            a.summary(10, 30)
        for lines in [
            [],
            [row(2, "1:1:0")],
            [row(1, "2:1:0,1:0:0")],
            [row(1, "1:1:0"), row(3, "2:0:0")],
            [row(1, "1:1:0"), row(1, "1:1:0")],
            [row(1, "1:1:0,2:2:0", 1)],
            [row(1, "1:1:0,2:1:0")],
            ["[10:00 TP0 PID1] rank0 slot budget slots=1", row(1, "1:1:0,2:0:0")],
        ]:
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                Timeline.read(lines)


if __name__ == "__main__":
    unittest.main()
