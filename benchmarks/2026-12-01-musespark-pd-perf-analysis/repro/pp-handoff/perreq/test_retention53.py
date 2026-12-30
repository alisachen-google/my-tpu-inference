"""Small admission and eviction examples for the FULL pressure model."""

from pathlib import Path
import tempfile
import unittest

from retention53 import admission, replay


def task(t, pages, finish=None):
    n = len(pages)
    finish = finish or t + 1
    row = (
        0,
        t * 1e6,
        (t + 0.5) * 1e6,
        finish * 1e6,
        n * 256,
        0,
        0,
        t * 1e6,
        0,
        0,
        0,
        n,
        0,
        0,
        0,
    )
    return (row, tuple(pages), n, True, -1)


class Capacity(unittest.TestCase):
    def test_duplicate_offer(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "x-decode-1-0.part")
            line = "[2026-12-30 00:10:10 TP0 PID111] ev=store_offer room=1 prompt=0\n"
            p.write_text(line + line + line.replace("room=1", "room=2"))
            result = admission(Path(d))
            self.assertIsNone(result["1"])
            self.assertEqual(result["2"][0], 1)

    def test_tail_and_prefix(self):
        tasks = [task(1, range(20)), task(3, range(20, 40)), task(5, range(20))]
        self.assertEqual(replay(tasks, 40 * 256, 0.5)[-1, 6], 8)
        self.assertEqual(replay(tasks, 29 * 256, 0.5)[-1, 6], 11)
        self.assertEqual(replay(tasks, 20 * 256, 0.5)[-1, 6], 20)

    def test_pinned_prefix(self):
        tasks = [
            task(1, range(20), finish=10),
            task(3, range(20, 40)),
            task(5, range(20)),
        ]
        self.assertEqual(replay(tasks, 35 * 256, 0.5)[-1, 6], 8)


if __name__ == "__main__":
    unittest.main()
