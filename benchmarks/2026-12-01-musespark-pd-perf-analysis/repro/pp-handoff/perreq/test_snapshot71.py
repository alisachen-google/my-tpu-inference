"""Guard against swapped labels, counting cores twice and incomplete pairs."""

from copy import deepcopy
import unittest
from snapshot_delta71 import compare, FIELDS


def fixture():
    m = {
        "warnings": 0,
        "sample_us": dict(tc0=[8, 9, 11], tc1=[9, 8, 8], core_max=[9, 9, 11]),
        "median_us": {"core_max": 9},
    }
    a = {k: 10 for cols in FIELDS.values() for k in cols}
    k0, k1 = "trace1/bench", "trace2/bench"
    b = dict(a, SCALAR_ISSUE=6)
    data = {k0: dict(counters=[a, a], measure=m), k1: dict(counters=[a, b], measure=m)}
    raw = dict(
        case="bench",
        kernel="v2",
        rows=32,
        layers=8,
        global_layers=2,
        cfg={},
        qblock_env=256,
        expert_groups=[],
        overrides={},
        traced=True,
        step_us_samples=[100] * 128,
    )
    old = dict(
        traces={k0: m, k1: m}, raw={k0: raw, k1: dict(raw, step_us_samples=[110] * 128)}
    )
    return data, old


class TestReplay(unittest.TestCase):
    def test_reversed_archive_order(self):
        data, old = fixture()
        d = compare(dict(reversed(data.items())), old)["bench"]
        self.assertAlmostEqual(d["scalar"], -20.0)
        self.assertAlmostEqual(d["wall"], 10.0)
        self.assertAlmostEqual(d["device"], 0.0)
        self.assertEqual(d["vector"], 0.0)

    def test_bad_metadata(self):
        data, old = fixture()
        for key in ["case", "rows", "cfg", "pps", "traced", "step_us_samples"]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                x = deepcopy(old)
                x["raw"]["trace2/bench"][key] = (
                    [] if key == "step_us_samples" else False
                )
                compare(data, x)

    def test_incomplete(self):
        data, old = fixture()
        data["trace2/bench"]["counters"].pop()
        with self.assertRaises(ValueError):
            compare(data, old)
        del data["trace2/bench"]
        del old["traces"]["trace2/bench"]
        del old["raw"]["trace2/bench"]
        with self.assertRaises(ValueError):
            compare(data, old)

    def test_profile_checks(self):
        data, old = fixture()
        data["trace2/bench"]["measure"]["median_us"]["core_max"] = 8
        with self.assertRaises(ValueError):
            compare(data, old)
        data, old = fixture()
        data["trace2/bench"]["measure"]["warnings"] = 1
        with self.assertRaises(ValueError):
            compare(data, old)
        data, old = fixture()
        old2 = deepcopy(old)
        old2["traces"]["trace1/bench"]["warnings"] = 1
        with self.assertRaises(ValueError):
            compare(data, old2)


if __name__ == "__main__":
    unittest.main()
