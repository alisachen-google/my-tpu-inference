"""Small synthetic local-core traces for PP attention gate attribution."""

import unittest

try:
    from xplane_pb2 import XSpace
except ModuleNotFoundError:
    XSpace = None

if XSpace is not None:
    from xplane_pp43 import extract, op_kind


def make_space(gate=True):
    xs = XSpace()
    for tc in range(2):
        p = xs.planes.add(name=f"/device:TPU:{tc}")
        mods = p.lines.add(name="XLA Modules", timestamp_ns=1)
        ops = p.lines.add(name="XLA Ops", timestamp_ns=1)
        p.event_metadata[0].name = "ogate43_L123_split3_fwd(0)"
        p.event_metadata[1].name = "%pp_ogate_fused.2"
        p.event_metadata[2].name = "%pp_dot_res_ws.3 = (f32[4096,256]) custom-call()"
        p.event_metadata[3].name = "%pp_dot_res_ws = () custom-call(f32[4096,256])"
        for rep in (1, 0, 2):
            base = rep * 50000000
            mods.events.add(metadata_id=0, offset_ps=base, duration_ps=30000000)
            if gate:
                ops.events.add(metadata_id=1, offset_ps=base, duration_ps=4000000)
            ops.events.add(
                metadata_id=2,
                offset_ps=base + 3000000,
                duration_ps=(10 + (rep if tc else 2 - rep)) * 1000000,
            )
            ops.events.add(
                metadata_id=3, offset_ps=base + 20000000, duration_ps=5000000
            )
    return xs


@unittest.skipIf(XSpace is None, "requires xplane_pb2 on PYTHONPATH")
class PPTraceTest(unittest.TestCase):
    def test_no_double_counting(self):
        r = extract(make_space(), layers=1)
        self.assertEqual(r["standalone_calls"], 1)
        self.assertEqual(r["sample_us"]["projection"], [12, 11, 12])
        self.assertEqual(r["sample_us"]["gate_and_projection"], [15, 14, 15])
        self.assertEqual(r["median_us"]["stage"], 30)
        self.assertEqual(r["median_us"]["other_dot"], 5)

    def test_pp_stage_variants(self):
        for name in ("tile35", "qtail44", "vlane46", "qguard47"):
            with self.subTest(name=name):
                xs = make_space()
                for plane in xs.planes:
                    plane.event_metadata[0].name = f"{name}_L54_split9_fwd(123)"
                self.assertEqual(extract(xs, layers=1)["median_us"]["stage"], 30)

    def test_fused(self):
        r = extract(make_space(False), layers=1)
        self.assertEqual(r["standalone_calls"], 0)
        self.assertEqual(r["median_us"]["standalone_gate"], 0)
        self.assertEqual(r["median_us"]["gate_and_projection"], 12)

    def test_w2_is_a_subset_of_expert_time(self):
        xs = make_space()
        for i, plane in enumerate(xs.planes):
            plane.event_metadata[4].name = "%gmm_v2-w2rp-sc-gm2.7"
            plane.event_metadata[5].name = "%gmm_v2-g_256-m_4096-act_silu"
            for rep in range(3):
                base = rep * 50000000 + 25000000
                plane.lines[1].events.add(
                    metadata_id=4, offset_ps=base, duration_ps=(1 + i) * 1000000
                )
                plane.lines[1].events.add(
                    metadata_id=5,
                    offset_ps=base + 2000000,
                    duration_ps=(3 - 2 * i) * 1000000,
                )
        stats = extract(xs, layers=1)["median_us"]
        self.assertEqual(stats["experts"], 4)
        self.assertEqual(stats["expert_w2"], 2)

    def test_missing_stage(self):
        xs = make_space()
        del xs.planes[0].lines[0].events[0]
        with self.assertRaises(ValueError):
            extract(xs, layers=1)

    def test_attribution(self):
        self.assertEqual(op_kind("%RPAm-p256-sw2048.1 = ..."), "swa")
        self.assertEqual(op_kind("%RPAm-p256-t4.1 = ..."), "global")
        self.assertIsNone(op_kind("%other pp_ogate_fused"))

    def test_mixed_layout(self):
        xs = make_space()
        del xs.planes[0].lines[1].events[0]
        with self.assertRaises(ValueError):
            extract(xs, layers=1)

    def test_one_core(self):
        xs = make_space()
        del xs.planes[1]
        with self.assertRaises(ValueError):
            extract(xs, layers=1)


if __name__ == "__main__":
    unittest.main()
