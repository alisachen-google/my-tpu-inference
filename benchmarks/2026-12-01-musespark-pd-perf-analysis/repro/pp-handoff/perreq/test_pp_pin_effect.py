import unittest
from pp_pin_effect import choice, group


def ex(dst="a", policy="fallback_no_affinity", token="one", scores=(1, 3)):
    return dict(
        pool="decode",
        load_name="decode_resident_kv",
        policy=policy,
        key=token,
        decision=dst,
        sampled_references=[["a", scores[0]], ["b", scores[1]]],
    )


class PinTests(unittest.TestCase):
    def test_ordered(self):
        self.assertEqual(choice(ex("b")), (True, 2))
        self.assertEqual(choice(ex(scores=(2, 2))), (False, 0))
        self.assertEqual(choice(ex("b", scores=(2, 2))), (True, 0))

    def test_incomplete(self):
        for bad in [
            [],
            [["a", 2]],
            [["a", 1], ["a", 2]],
            [["a", 2], ["b", float("nan")]],
        ]:
            with self.assertRaises(ValueError):
                choice(dict(ex(), sampled_references=bad))

    def test_wrong_metric(self):
        with self.assertRaises(ValueError):
            choice(dict(ex(), load_name="load"))

    def test_bad_decision(self):
        with self.assertRaises(ValueError):
            choice(ex("c"))

    def test_truncate(self):
        r = group(
            enumerate(
                [
                    ex("b"),
                    ex(token="two"),
                    ex("b", "sticky"),
                    ex("a", "sticky", "two"),
                    ex("a", "fallback_overloaded"),
                    ex("a", "sticky"),
                ]
            )
        )
        self.assertEqual(
            [x[0] for x in r.values()],
            ["moved", "ordinary", "next_moved", "next_ordinary", "spill", "untracked"],
        )

    def test_conflict(self):
        with self.assertRaises(ValueError):
            group(enumerate([ex("a"), ex("b", "sticky")]))

    def test_unseen(self):
        self.assertEqual(group([(0, ex("a", "sticky"))]), {0: ("untracked", None)})
