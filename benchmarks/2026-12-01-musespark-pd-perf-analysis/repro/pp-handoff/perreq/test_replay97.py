"""Unit checks for the eviction, lead time and local-copy diagnostics."""

from contextlib import redirect_stdout
from pathlib import Path
import gzip
import io
import tempfile
import unittest

from tree66 import PAGE
from output_tail72 import replay
from trace97 import Replay
from timing97 import condition, run, detail
from lrtime97 import sample


def turn(t, path, *, duration=1, limit=None, tail=0):
    prompt = len(path) - tail
    bound = (prompt, prompt, len(path), len(path))
    return (
        t * 1e6,
        (t + duration) * 1e6,
        prompt if limit is None else limit,
        prompt,
        prompt,
        0,
        path,
        bound,
    )


class TestReplay(unittest.TestCase):
    def test_last_reuse(self):
        rows = [turn(0, [0, 1]), turn(2, [0, 1]), turn(5, [2, 3]), turn(8, [0, 1])]
        r = Replay([1] * 4, 2).run(rows, verify=True, record=True)
        self.assertEqual(r.stats["incoming"], 6)
        self.assertEqual(r.stats["victims"], 2)
        self.assertEqual(r.costs, [2, 0, 2, 2])
        self.assertEqual([x["count"] for x in r.record], [2, 2, 1, 1])
        self.assertEqual(
            [x["delay"] for x in r.record], [3, 3, float("inf"), float("inf")]
        )
        self.assertEqual(r.record[0]["age"], 2)

    def test_shared_locked(self):
        rows = [
            turn(0, [0, 1, 2]),
            turn(2, [0, 1, 3], duration=6),
            turn(3, [0, 4, 5], duration=3),
            turn(7, [0, 1, 3], duration=4),
        ]
        for policy in (
            "lru",
            "repeat",
            "prior",
            "light",
            "peer",
            "recent",
            "short",
            "fast",
            "output",
            "shallow",
            "reused",
        ):
            s = Replay([1] * 6, 6, policy, 30).run(rows, verify=True, record=True)
            self.assertNotIn("overcommit", s.stats)
            a = Replay([1] * 6, 6, policy, 30).run(rows, verify=True, record=False)
            self.assertEqual(a.costs, s.costs)

    def test_full_budget(self):
        rows = [turn(0, [0, 1], duration=5), turn(1, [2, 3], duration=8)]
        r = Replay([1] * 4, 3).run(rows, verify=True, record=True)
        self.assertGreater(r.stats["overcommit"], 0)
        self.assertEqual(r.stats["peak_excess"], 1)

    def test_same_as_leaf_lru(self):
        rows = [
            turn(0, [0, 1, 2], tail=1),
            turn(2, [0, 1, 3], limit=1),
            turn(4, [0, 4, 5]),
            turn(6, [0, 1, 6], tail=1),
        ]
        sizes = [1] * 7
        for n in (3, 4, 7):
            ref = replay((sizes, rows), n * PAGE, "minus", verify=True)
            x = Replay(sizes, n).run(rows, record=True, verify=True)
            for k in ("large", "abs_err", "incoming", "overcommit", "peak_excess"):
                self.assertEqual(ref[k], x.stats[k])

    def test_future_input_can_change_record_only(self):
        a = [turn(0, [0, 1]), turn(4, [2, 3])]
        x = Replay([1] * 4, 2).run(a, record=True)
        y = Replay([1] * 4, 2).run(a + [turn(15, [0, 1])], record=True)
        self.assertEqual(x.costs, y.costs[:2])
        self.assertNotEqual(x.record[0]["delay"], y.record[0]["delay"])

    def test_boundaries_and_order(self):
        data = (
            [1] * 4,
            [turn(3, [2, 3], duration=6), turn(1, [0, 1], duration=12, limit=1)],
            [5e6, 10e6],
        )
        _, rows = condition(data, lead=0, preserve=True)
        self.assertEqual([r[0] for r in rows], [5e6, 5e6])
        self.assertEqual([r[6] for r in rows], [[0, 1], [2, 3]])
        _, rows = condition(data, lead=1, preserve=False)
        self.assertEqual([r[0] for r in rows], [4e6, 9e6])
        with self.assertRaises(AssertionError):
            condition(data, lead=-1)
        self.assertEqual(detail([data])["within_window_max_pages"], 1)

    def test_extension(self):
        rows = [turn(0, [0, 1, 2]), turn(5, [0, 1, 3], limit=1)]
        data = [([1] * 4, rows, [0.0, 5e6])]
        self.assertEqual(run(data, 6 * PAGE)["incoming"], 5)
        self.assertEqual(run(data, 6 * PAGE, extend_full=True)["incoming"], 4)

    def test_rank0_only(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "role.gz"
            with gzip.open(path, "wt") as f:
                for rank in [0, 1, 7]:
                    print(
                        f"[TP{rank}] ev=local_full_restore pages=256 took=0.5 verified=1 read_s=0.1 write_s=0.1 upload_s=0.1 check_s=0.05",
                        file=f,
                    )
            buf = io.StringIO()
            with redirect_stdout(buf):
                sample(path)
            self.assertIn("count 1 verified 1", buf.getvalue())
            self.assertIn("500.", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
