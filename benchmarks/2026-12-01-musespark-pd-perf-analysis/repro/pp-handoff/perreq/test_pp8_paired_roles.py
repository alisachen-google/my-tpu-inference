"""Mapping of a replicated pair of two-host slices onto P, D, D, idle."""

import unittest

from pp_busy_ranks import resolve_process


def paired(job, replica, completion, prefill=1):
    proc = f"j-sglang-server-{job}/j-sglang-server-{replica}-{completion}-abc12/worker"
    return resolve_process(proc, prefill, "paired")


class TestRoles(unittest.TestCase):
    def test_three_active_workers(self):
        self.assertEqual(paired(0, 0, 0), "P0")
        self.assertEqual(paired(0, 0, 1), "D0")
        self.assertEqual(paired(1, 1, 0), "D1")

    def test_ambiguous_layout(self):
        for v in ((1, 1, 1), (0, 1, 0), (1, 0, 1), (0, 0, 2), (0, 0, 0, 2)):
            with self.subTest(case=v), self.assertRaises(ValueError):
                paired(*v)
        with self.assertRaises(ValueError):
            resolve_process("missing-pod", 1, "paired")

    def test_previous_layouts(self):
        proc = "j-sglang-server-0/j-sglang-server-0-2-abc/worker"
        self.assertEqual(resolve_process(proc, 1, True), "D1")
        self.assertEqual(resolve_process("j-decode1-0/pod", 1, False), "D1")
        self.assertEqual(resolve_process("j-prefill-0/pod", 1, False), "P0")


if __name__ == "__main__":
    unittest.main()
