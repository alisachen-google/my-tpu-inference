import unittest
from collections import defaultdict
from pp_store_gap import scan, estimate


class StoreGap(unittest.TestCase):
    def sample(self):
        p = [
            (
                t,
                "admit",
                dict(room=str(i), sid="prefix", prompt=105000, device=512, host=0),
            )
            for i, t in enumerate((100, 200))
        ]
        pushes = defaultdict(list, prefix=[(130, 0, dict(len=100000, windows=1))])
        drops = defaultdict(list)
        offers = {
            str(i): (t, i, dict(prompt=104960, sid="prefix", offered_pages=0))
            for i, t in enumerate((99, 196))
        }
        router = {
            str(i): dict(
                key="x",
                decision=f"d{i}",
                routed=t - 5,
                policy="fallback_overloaded",
                load_name="decode_resident_kv",
                rejection="primary:load",
                sampled_references=[("d0", 1_550_000), ("d1", 1_000_000)],
            )
            for i, t in enumerate((100, 200))
        }
        return p, pushes, drops, offers, router, 140, 250

    def test_other(self):
        data = self.sample()
        rows, stats = scan(*data, 50000)
        self.assertEqual((stats["requests"], stats["fresh"]), (1, 104488))
        self.assertEqual((rows[0]["cat"], rows[0]["backed"]), ("other", 99488))
        data[4]["1"]["key"] = "unrelated"
        self.assertEqual(scan(*data, 50000)[0][0]["backed"], 0)

    def test_window_deducts_what_is_local(self):
        data = self.sample()
        f = data[3]["1"][2]
        f.update(reason="window_missing", stored_pages=50)
        rows, _ = scan(*data, 50000)
        self.assertEqual((rows[0]["cat"], rows[0]["extra_full"]), ("window", 12288))
        f.update(stored_pages=1)
        self.assertEqual(scan(*data, 50000)[0][0]["extra_full"], 0)

    def test_uncertain_retention(self):
        for ts in [130, 150, 196, 210]:
            data = self.sample()
            data[2]["prefix"].append((ts, 0, 1))
            self.assertEqual(scan(*data, 50000)[0][0]["still"], ts > 196)
        data = self.sample()
        data[1]["prefix"][0][2]["windows"] = 0
        self.assertFalse(scan(*data, 50000)[0][0]["still"])
        data = self.sample()
        data[1]["prefix"][0] = (196, 0, dict(len=100000, windows=1))
        self.assertFalse(scan(*data, 50000)[0][0]["still"])

    def test_consistency(self):
        data = self.sample()
        data[4]["1"]["decision"] = "d0"
        with self.assertRaises(ValueError):
            scan(*data, 50000)
        data = self.sample()
        data[3]["1"][2]["sid"] = "unrelated"
        with self.assertRaises(ValueError):
            scan(*data, 50000)
        data = self.sample()
        data[0].append(data[0][-1])
        with self.assertRaises(ValueError):
            scan(*data, 50000)

    def test_sensitivity(self):
        data = self.sample()
        rows, _ = scan(*data, 50000)

        def changed():
            return estimate(data[0], data[4], 140, 250, rows)["hit_backed"]

        self.assertEqual(changed(), 99488)
        data[4]["1"]["rejection"] = "guardrail:waiting"
        self.assertEqual(changed(), 0)
        data[4]["1"]["rejection"] = "primary:load"
        data[4]["1"]["sampled_references"][0] = ("d0", 2_000_000)
        self.assertEqual(changed(), 0)
        data[4]["1"]["sampled_references"][0] = ("d0", 1_550_000)
        data[4]["1"]["load_name"] = "reqs"
        self.assertEqual(changed(), 0)
