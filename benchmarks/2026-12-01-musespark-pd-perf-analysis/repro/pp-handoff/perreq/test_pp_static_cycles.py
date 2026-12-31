import unittest
from pp_static_cycles import audit, draft_starts


def event(rank, t, label="a"):
    return dict(
        ph="X",
        ts=t * 1e6,
        name=f"dflash_draft_worker_{label}_fwd",
        pid="worker-0-1-exos",
        tid=rank,
    )


def group(span, osl):
    return {
        "v": {
            "begin": {"epoch": 100},
            "end": {"epoch": 102},
            "rows": {0: {"end": 1, "span": span, "osl": osl}},
        }
    }


class StaticCycles(unittest.TestCase):
    def test_lanes(self):
        e = [event(3, 10), event(1, 12), event(1, 14), event(3, 16)]
        self.assertEqual([t for t, _ in draft_starts(e, 2)], [11, 15])
        for args in (
            e[:-1],
            e + [event(2, 17)],
            e[:3] + [event(3, 16, "b")],
            [],
            [event(3, 10)] * 2 + [event(1, 10)] * 2,
        ):
            with self.assertRaises(ValueError):
                draft_starts(args, 2)

    def test_sampled_programs_and_other_workers(self):
        events = [
            event(1, 2),
            dict(event(1, 10), name="sample_L3_split5_fwd"),
            dict(event(2, 12), name="sample_L3_split5_fwd"),
            dict(event(1, 14), name="sample_L3_split5_fwd", pid="worker-0-0-exos"),
            dict(event(2, 16), name="sample_L3_split5_bwd"),
        ]
        self.assertEqual(
            draft_starts(events, 2, "sample_L3_"), [(11, "sample_L3_split5_fwd")]
        )
        for marker in ["", "  ", "missing_", "dflash_draft_worker_"]:
            with self.assertRaises(ValueError):
                draft_starts(events, 2, marker)

    def test_bounds(self):
        ticks = [(100.250, "x"), (100.6, "x"), (101.01, "y")]
        z = audit(group(0.5, 25), ["v"], ticks, 8)
        self.assertEqual(z["infeasible"], 0)
        self.assertEqual(audit(group(0.5, 26), ["v"], ticks, 8)["infeasible"], 1)
        self.assertEqual(audit(group(0.5, 26), ["v"], ticks, 8, 0.02)["infeasible"], 0)
        z = audit(group(0.001, 200), ["v"], ticks, 8)
        self.assertEqual(
            [z[k] for k in ("infeasible", "under_10ms", "no_step")], [1, 1, 1]
        )

    def test_clock(self):
        for visits, ticks in [(["v"], []), (["v", "v"], [(101, "x")])]:
            with self.assertRaises(ValueError):
                audit(group(0.5, 200), visits, ticks, 8)
        with self.assertRaises(ValueError):
            audit(group(0.5, 200), ["v"], [(101, "x")], 0)
