import unittest
from pp_branch_gaps import scan, stamp


def event(rank=0, t="23:59:58", key=1, prefix=0, depth=8, branch=8, add=""):
    return f"[2000-01-01 {t} PP{rank} PID5] Recompute diag: rid={key} isl=12 full_kv_hit={depth} swa_branch={branch} prefix={prefix} uncached={12 - prefix} {add}".encode()


class Gaps(unittest.TestCase):
    def test_duplicate(self):
        r = scan(
            [event(1), event(), event(prefix=4), event(key=2, prefix=4)], 86398, 1
        )["stats"]
        self.assertEqual(
            (r["requests"], r["continuations"], r["from_zero"], r["gap"], r["fresh"]),
            (2, 1, 1, 12, 20),
        )

    def test_boundary(self):
        r = scan(
            [
                event(t="00:00:01"),
                event(0, t="23:59:57"),
                event(t="00:00:00", prefix=4),
            ],
            86398,
            1,
        )["stats"]
        self.assertEqual((r["requests"], r["gap"]), (1, 4))

    def test_unrelated(self):
        r = scan([event(branch=None), event(key=2, prefix=8)], 86398, 1)["stats"]
        self.assertEqual((r["requests"], r["branches"]), (2, 0))

    def test_log(self):
        prefix = b"[2000-01-01 23:59:59 PP7 PID9] SWA drop diag: "
        r = scan([prefix + b"error AttributeError", prefix + b"node=2"], 86398, 1)
        self.assertEqual((r["drop"], r["diagnostic_errors"]), ({7: 1}, {7: 1}))

    def test_interleaving(self):
        r = scan(
            [b"prefix" + event(add="tail=34:8:1:H:-(0)|root ") + event(key=3)], 86398, 1
        )
        self.assertEqual((r["stats"]["requests"], r["tier"]), (2, {"H/-(0)": 1}))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            scan([event(depth=3)], 86398, 1)
        with self.assertRaises(ValueError):
            stamp("00:90:00")
        with self.assertRaises(ValueError):
            scan([], 1, 1)

    def test_missing(self):
        r = scan([event().split(b" isl=")[0]], 86398, 1)
        self.assertEqual(r["stats"]["broken"], 1)
