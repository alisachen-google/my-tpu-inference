"""Exercise D admission attribution in physical eviction order."""

import unittest
from dual98 import REAL, fixture
from pp_d_miss_pages import report
from test_occupancy100 import req


class TestMoves(unittest.TestCase):
    def setUp(self):
        fixture.set_global_server_args_for_scheduler(
            fixture.ServerArgs(model_path="dummy", page_size=4)
        )

    def test_reentry(self):
        seq = [
            req(0, 1, 2, 32 * REAL, 1),
            req(10, 11, 12, 32 * REAL, 1, seed=80),
            req(40, 41, 42, 32 * REAL, 1),
        ]
        z = report(([1] * 120, seq), 36 * REAL, 128 * REAL, 4)
        first, _, last = [dict(zip(z["labels"], row, strict=True)) for row in z["rows"]]
        self.assertEqual(first["first"], 24)
        self.assertEqual(last["miss_full"], 24)
        self.assertEqual(last["miss_swa"], 0)
        self.assertEqual(last["forced"], 8)
        self.assertEqual(last["lost_within_10"], 0)
        self.assertEqual(last["lost_within_30"], 24)
        self.assertEqual(sum(x[0] for x in z["rows"]), 96)

    def test_first_visible(self):
        seq = [req(0, 2, 3, 32 * REAL, 1), req(1, 5, 7, 32 * REAL, 1)]
        z = report(([1] * 50, seq), 128 * REAL, 128 * REAL, 4)
        self.assertEqual(z["rows"][1][z["labels"].index("pending")], 24)


if __name__ == "__main__":
    unittest.main()
