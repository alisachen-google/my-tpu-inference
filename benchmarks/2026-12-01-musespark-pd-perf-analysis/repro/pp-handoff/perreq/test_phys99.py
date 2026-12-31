"""Physical replay regression checks, CPU and a fresh mock hybrid cache."""

import unittest

from dual98 import REAL, fixture, replay
from phys99 import Placement
from test_dual98 import item


def placed(rows, *, full=1024, win=128, ps=4, contiguous=True):
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=ps)
    )
    group = ([1] * (max(max(r[-1]) for r in rows) + 1), rows)
    args = (group, full * REAL, win * REAL, True, ps, 0, True)
    plan = Placement(contiguous)
    observed = replay(*args, placement=plan)
    assert observed == replay(*args)
    return plan


class TestPlacement(unittest.TestCase):
    def test_interior_group_boundary(self):
        for n in [0, 31, 32, 43, 44, 55, 56, 92]:
            p = max(1, n * 4)
            row = item(2, list(range(p)), length=n * 1024 if n else 1)
            plan = placed([row])
            v = plan.rows[0]
            full = max(0, (n - 32) // 12) * 12
            self.assertEqual(v[4:7], [full, full, 2 * full])
            self.assertEqual(v[8:10], [min(32, n)] * 2)
            self.assertFalse(plan.mask.any())

    def test_rebind_and_eviction(self):
        p = list(range(256))
        r = [
            item(0, p, first=5, end=12),
            item(1, p, first=6, end=9),
            item(7, p),
            item(14, list(range(300, 460))),
            item(18, p + list(range(500, 518))),
        ]
        for ps in (4, 256):
            for contig in (True, False):
                plan = placed(r, full=520, win=32, ps=ps, contiguous=contig)
                self.assertGreater(plan.stat["rebind"], 0)
                self.assertEqual(plan.rows[2][3], 248)
                self.assertFalse(plan.mask.any())

    def test_page_ids_independent_of_unit_width(self):
        rows = [
            item(0, list(range(256))),
            item(6, list(range(263))),
            item(8, list(range(300, 557))),
            item(10, list(range(256))),
        ]
        self.assertEqual(placed(rows, ps=4).rows, placed(rows, ps=256).rows)

    def test_holes_and_growth(self):
        rows = [
            item(0, list(range(350)), length=60003, outputs=2049),
            item(4, list(range(480, 520)), length=9345, outputs=8),
            item(9, list(range(256))),
        ]
        layout = placed(rows, full=275)
        self.assertEqual(len(layout.rows), 3)
        self.assertFalse(layout.mask.any())


if __name__ == "__main__":
    unittest.main(verbosity=2)
