"""Synthetic page and leaf replacement tests. No benchmark records."""

import random
import unittest

from retention53 import PAGE
from segment66 import compact, score
from tree66 import Cache, replay
from test_retention53 import task
from victim60 import simulate


def example():
    rng = random.Random(19)
    for seed in range(7):
        pages = 0
        samples = []
        work = []
        for i in range(50):
            t = i + 1
            history = rng.choice(samples) if samples else ()
            kept = rng.randint(0, len(history))
            suffix = rng.randint(12, 19)
            p = tuple(history[:kept]) + tuple(range(pages, pages + suffix))
            pages += suffix
            samples.append(p)
            r, b, n, v, a = task(t, p, finish=t + 8)
            r = list(r)
            r[7] = (t + rng.randint(0, 5)) * 1e6
            r[2] = (t + 6) * 1e6
            work.append((r, b, n, v, a))
        yield work


class Compressed(unittest.TestCase):
    def test_segments_reproduce_page_evictions_and_early_match(self):
        for g in example():
            data = compact(g)
            for cap in [36, 87, 181, 600]:
                for wait in [None, 0, 1, 3]:
                    expected = simulate(
                        g, cap * PAGE, 0, touch_delay=wait, backlog_only=True
                    )
                    got = score(
                        data,
                        cap * PAGE,
                        delay=wait or 0.0,
                        touch=wait is not None,
                        verify=True,
                    )
                    for key in (
                        "requests",
                        "actual",
                        "incoming",
                        "overcommit",
                        "evicted",
                    ):
                        self.assertEqual(
                            got[key], expected["evictions" if key == "evicted" else key]
                        )

    def test_waiting_reclaimable_and_complete_transaction(self):
        for g in example():
            data = compact(g)
            for cap in [60, 160]:
                score(data, cap * PAGE, queue=True, verify=True)
                for mode in (
                    "none",
                    "touch",
                    "defer",
                    "complete",
                    "refresh",
                    "covered",
                ):
                    out = replay(data, cap * PAGE, mode=mode, verify=True)
                    self.assertEqual(out["requests"], len(g))

    def test_no_cross_request_reuse_of_private_tail(self):
        work = [
            task(1, range(25), finish=4),
            task(2, range(25), finish=6),
            task(7, range(25)),
        ]
        for mode in ("none", "touch", "defer", "complete", "refresh", "covered"):
            got = replay(compact(work), 60 * PAGE, mode=mode, verify=True)
            self.assertEqual(got["incoming"], 25 + 25 + 8)
            self.assertEqual(got["overcommit"], 0)


class Locks(unittest.TestCase):
    def test_split_preserves_locks_and_later_unlock(self):
        q = Cache([8, 12, 4], 30)
        p = [0, 1, 2]
        q.release(p, 3, *q.admit(p, 0)[:2])
        a = q.admit(p, 3)
        b = q.admit(p, 1)
        self.assertEqual(a[0].parent, b[0])
        self.assertEqual(b[0].pins, 2)
        self.assertEqual(q.memory, 40)
        q.trim({})
        self.assertEqual(q.memory, 40)
        q.release(p, 3, *a[:2])
        q.trim({})
        self.assertEqual(q.memory, 24)
        self.assertEqual(b[0].pins, 1)
        q.release(p, 3, *b[:2])
        q.validate({})
        self.assertEqual(q.memory, 24)

    def test_pressure_chooses_oldest_unhinted_then_hinted(self):
        t = Cache([1, 1, 1], 3)
        for a in [0, 1, 2]:
            t.release([a], 1, *t.admit([a], 0)[:2])
        t.cap = 1
        old = t.root.children[0]
        t.trim({old})
        self.assertEqual([old], list(t.leaves))
        t.cap = 0
        t.trim({old})
        self.assertFalse(t.root.children)
        self.assertEqual(t.memory, 0)
        self.assertEqual(t.stats["waiting_evicted"], 1)

    def test_partial_hint_does_not_split_or_pin(self):
        t = Cache([4, 6, 8], 22)
        p = [0, 1, 2]
        t.release(p, 3, *t.admit(p, 0)[:2])
        node = t.root.children[0]
        leaf, _, held = t.read(p, 2, hint=True, whole=False)
        self.assertEqual((leaf, held), (node, 10))
        leaf, _, held = t.read(p, 2, hint=True, whole=True)
        self.assertEqual((leaf, held), (t.root, 0))
        self.assertEqual(node.pins, 0)
        self.assertEqual(node.label, p)
        t.validate({})


if __name__ == "__main__":
    unittest.main()
