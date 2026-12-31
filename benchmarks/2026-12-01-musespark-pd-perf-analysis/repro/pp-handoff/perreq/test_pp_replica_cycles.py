import unittest
from pp_replica_cycles import Clock, clocks, bound


def ev(worker, rank, t, split=1, line=385):
    return dict(
        ph="X",
        pid=worker,
        tid=rank,
        ts=t * 1e6,
        name=f"dflash_draft_worker_L{line}_split{split}_fwd",
    )


def group(osl=18):
    return {
        "v": {
            "begin": {"epoch": 1},
            "end": {"epoch": 2},
            "rows": {0: {"end": 0.7, "span": 0.6, "osl": osl}},
        }
    }


class ReplicaCycles(unittest.TestCase):
    def test_split(self):
        events = [
            ev(w, i, t, i + 2 * t) for w in ["a", "b"] for i in [0, 1] for t in [1, 2]
        ]
        self.assertEqual(clocks(events, 2, 2), [Clock((1, 2), (1, 2))] * 2)
        for other in (
            events[:-1],
            events[:-1] + [ev("b", 1, 2, 4)],
            events[:-1] + [ev("b", 1, 2, 5, 384)],
            events[:4],
            events[:-2],
            events + [ev("b", 1, 3)],
        ):
            with self.assertRaises(ValueError):
                clocks(other, 2, 2)

    def test_boundary_skew(self):
        c = Clock((1, 2, 3), (1.2, 2.1, 3.1))
        self.assertEqual(c.count(1.2, 2), 1)
        self.assertEqual(c.count(1.21, 2), 0)
        self.assertEqual(c.count(2, 3), 1)
        self.assertEqual(c.count(1.21, 3.01), 2)

    def test_replica_bound(self):
        c = [Clock((1.2,), (1.2,)), Clock((1.3,), (1.3,))]
        for length, single, pooled in [(25, 0, 0), (26, 1, 0), (34, 1, 1)]:
            d = bound(group(length), ["v"], c, 8)
            self.assertEqual(
                (d["single_infeasible"], d["pooled_infeasible"]), (single, pooled)
            )
        self.assertEqual(bound(group(1), ["v"], c, 8)["ineligible"], 1)

    def test_scope(self):
        c = Clock((1.8,), (1.8,))
        self.assertEqual(bound(group(), ["v"], [c], 8)["none"], 1)
        for visits, workers, w in [
            (["v", "v"], [c], 8),
            (["v"], [], 8),
            (["v"], [c], 0),
            (["v"], [Clock((4,), (4,))], 8),
        ]:
            with self.assertRaises(ValueError):
                bound(group(), visits, workers, w)
