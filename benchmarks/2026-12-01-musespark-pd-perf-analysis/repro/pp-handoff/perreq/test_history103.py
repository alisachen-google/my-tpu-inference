"""Causality and accounting tests on synthetic, local inputs."""

import unittest
from types import SimpleNamespace

from history103 import Online
from tree103 import Input, Model

SEC = 1_000_000


def example(h, n, ts, watched=1):
    h.time = ts * SEC
    h.arrive(n, [watched], 2560, 0)
    h.finish(n, [watched, 100 + n], 2560, 1, 0, h.time - 2, h.time - 1)


def query(h, n, t, path):
    h.time = t * SEC
    h.arrive(n, path, 2560, 0)


def walk(h, t):
    h.time = t * SEC
    h.before_walk()


class Causal(unittest.TestCase):
    def test_no_early_positive(self):
        h = Online("hits", 90, 10, False)
        example(h, 1, 0)
        query(h, 2, 7, [1, 2])
        walk(h, 9)
        self.assertFalse(h.total)
        walk(h, 10)
        self.assertEqual((h.samples[0], h.total[0]), (1, 1))
        self.assertFalse(h.seeking)

    def test_too_late_while_no_eviction(self):
        h = Online("context", 180, 10, False)
        example(h, 1, 0)
        query(h, 2, 11, [1, 2])
        walk(h, 80)
        self.assertEqual((h.samples[0], h.total[0]), (0, 1))
        self.assertFalse(h.learning)

    def test_time_conditioning(self):
        h = Online("context", 180, 10, True)
        example(h, 1, 0)
        query(h, 2, 15, [1])
        query(h, 3, 23, [1])
        walk(h, 49)
        self.assertFalse(h.total)
        walk(h, 50)
        self.assertEqual([h.samples[i] for i in range(5)], [0, 1, 0, 0, 0])
        self.assertEqual([h.total[i] for i in range(5)], [1, 1, 0, 0, 0])

    def test_two_waiters_independent(self):
        # Second input arrived before the first reply. Both end up
        # watching the same page. A later input supplies one hit each.
        h = Online("length", 90, 10, False)
        for n in [1, 2]:
            h.arrive(n, [1], 2560, 0)
        for n in [1, 2]:
            h.time = n * SEC
            h.finish(n, [1, n + 10], 2560, 1, 0, 0, 1)
        query(h, 3, 7, [1])
        walk(h, 12)
        self.assertEqual((h.samples[0], h.total[0]), (2, 2))

    def test_missing_and_empty(self):
        h = Online("length", 90, 10, False)
        h.arrive(1, [], 0, 0)
        h.finish(1, [], 0, 1, 0, 0, 0)
        self.assertFalse(h.learning)
        example(h, 2, 2)
        h.remove(SimpleNamespace(label=[1]))
        self.assertNotIn(1, h.tags)
        walk(h, 12)
        self.assertFalse(h.seeking)
        self.assertEqual(h.total[0], 1)

    def test_ids_not_features(self):
        scores = []
        for i in (13, 83991):
            h = Online("context", 180, 30, True)
            example(h, 1, 3, i)
            walk(h, 12)
            scores.append((h.tags[i][1], h.value(SimpleNamespace(label=[i], last=15))))
        self.assertEqual(*scores)
        self.assertEqual(scores[0][1], (-9 * SEC, 15))

    def test_no_effect_from_appended_events(self):
        class Observe(Online):
            def value(self, v):
                score = super().value(v)
                self.records.append((self.time, v.label[0], score))
                return score

        def play(ids):
            h = Observe("context", 180, 10, True)
            h.records = []
            rows = []
            for i, n in enumerate(ids):
                t = 3 * i * SEC
                rows.append([t, t + SEC, t + 2 * SEC, 2560, 1, 10, [2 * n, 2 * n + 1]])
            result = Model(Input(([2, 8] * 5, rows)), 21, h).play(True)
            self.assertFalse(result.get("over"))
            self.assertFalse(h.ctx)
            return h.records

        ids = [0, 1, 2, 3, 0, 3, 2, 0] * 4
        a = play(ids)
        self.assertTrue(a)
        b = play(ids + [4, 4, 2, 3] * 5)
        self.assertEqual(a, [v for v in b if v[0] < 3 * len(ids) * SEC])


if __name__ == "__main__":
    unittest.main()
