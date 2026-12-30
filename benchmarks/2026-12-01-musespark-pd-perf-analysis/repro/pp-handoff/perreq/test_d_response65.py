"""Check exact and mixed page boundaries with fabricated request metrics."""

import unittest

from d_response65 import boundary, totals


class Pages(unittest.TestCase):
    def check(self, prompt, out, next_prompt, held):
        return boundary(prompt, out, next_prompt, held, page=8, window=7)

    def test_pure_pages_start_at_first_aligned_output(self):
        b = self.check(8, 16, 31, 24)
        self.assertEqual(b["response_pages"], 2)
        self.assertEqual(b["mixed_pages"], 0)
        self.assertEqual(b["held_response_pages"], 2)
        self.assertEqual(b["cross_tokens"], 16)

    def test_first_mixed_page_does_not_count_as_output_only(self):
        b = self.check(15, 17, 31, 16)
        self.assertEqual(b["input_pages"], 1)
        self.assertEqual(b["response_pages"], 2)
        self.assertEqual(b["mixed_pages"], 1)
        self.assertEqual(b["held_response_pages"], 0)
        self.assertEqual(b["cross_tokens"], 1)
        self.assertEqual(b["exposed_pages"], 1)
        self.assertEqual(b["above_limit"], 0)

    def test_window_and_next_prompt_clamp(self):
        b = self.check(15, 17, 30, 8)
        self.assertEqual(b["exposed_pages"], 0)
        self.assertEqual(b["response_turns"], 1)
        self.assertEqual(b["headroom"], 1)
        self.assertEqual(b["response_pages"], 2)
        self.assertEqual(self.check(15, 17, 20, 16)["above_limit"], 1)
        self.assertEqual(self.check(15, 17, 23, 16)["above_limit_if_one_more"], 1)

    def test_another_earlier_long_prompt_is_not_prior_response(self):
        b = self.check(7, 2, 39, 32)
        self.assertEqual(b["cross_tokens"], 2)
        self.assertEqual(b["beyond_response"], 1)
        self.assertEqual(b["held_response_pages"], 0)

    def test_only_full_pages_and_nonzero_hold_is_evidence(self):
        b = self.check(9, 6, 7, 0)
        self.assertEqual(b["positive"] + b["response_pages"] + b["mixed_pages"], 0)
        with self.assertRaises(AssertionError):
            self.check(10, 9, 37, 7)

    def test_general_lengths(self):
        for page in [1, 2, 5, 8]:
            for p in range(0, 20):
                for o in range(0, 17):
                    b = boundary(p, o, 300, 300 // page * page, page, 7)
                    self.assertEqual(
                        sum(
                            b[k]
                            for k in ["input_pages", "mixed_pages", "response_pages"]
                        ),
                        (p + o) // page,
                    )
                    self.assertEqual(b["exposed_pages"], b["response_pages"])
                    self.assertEqual(b["held_response_pages"], b["response_pages"])


def row(i):
    return {
        "metadata": {
            "request_start_ns": i * 10**9,
            "request_end_ns": i * 10**9 + 1,
            "x_correlation_id": "A",
            "benchmark_phase": "profiling",
        },
        "metrics": {
            k: {"value": v}
            for k, v in (
                ("input_sequence_length", 15 if i == 1 else 32),
                ("usage_prompt_tokens", 15 if i == 1 else 32),
                ("output_sequence_length", 13),
                ("usage_completion_tokens", 13),
                ("usage_prompt_cache_read_tokens", 0 if i == 1 else 24),
            )
        },
    }


class Pairs(unittest.TestCase):
    def test_same_dest(self):
        records = [row(2), row(1)]
        rooms = {"2": (1, 5, 24, 1)}
        routing = {i: {"room": i, "decision": "a"} for i in (1, 2)}
        t = totals(records, rooms, routing, 8, 7, {"2": (32, 16, 8)})
        self.assertEqual(
            (
                t["pairs"],
                t["response_also_at_p"],
                t["held_response_pages"],
                t["size_ok"],
            ),
            (1, 1, 1, 1),
        )
        routing[1]["decision"] = "b"
        self.assertEqual(totals(records, rooms, routing, 8, 7)["moved"], 1)

    def test_client_includes_decode(self):
        t = totals(
            [row(1), row(2)],
            {"2": (1, 5, 24, 1)},
            {i: {"room": i, "decision": "a"} for i in [1, 2]},
            8,
            7,
            {"2": (32, 8, 0)},
        )
        self.assertEqual(
            (t["d_beats_p"], t["client_is_max"], t["response_also_at_p"], t["d_extra"]),
            (1, 1, 0, 16),
        )

    def test_pre_window_opportunity_not_a_physical_transfer(self):
        routing = {i: {"room": i, "decision": "a"} for i in [1, 2]}
        t = totals([row(1), row(2)], {}, routing, 8, 7, {"2": (32, 8, 24)})
        self.assertEqual(
            (
                t["p_extra"],
                t["p_before_window"],
                t["p_same"],
                t["p_prev"],
                t["p_same_zero"],
            ),
            (32, 24, 24, 8, 24),
        )
        self.assertEqual(
            t["total_p"], t["p_extra"] + t["d_extra"] + t["both"] + t["neither"]
        )
        self.assertEqual(t["no_admit"], 1)

    def test_missing_route_interrupts_stream(self):
        routing = {i: {"room": i, "decision": "a"} for i in (1, 3)}
        t = totals([row(1), row(2), row(3)], {}, routing, 8, 7)
        self.assertEqual((t["pairs"], t["no_route"]), (0, 1))

    def test_reject_conflicting_assignments(self):
        routing = {i: {"room": i, "decision": "a"} for i in (1, 2)}
        holds = {"1": (0, 1, 8, 1), "2": (1, 2, 24, 1)}
        with self.assertRaises(AssertionError):
            totals([row(1), row(2)], holds, routing, 8, 7)


if __name__ == "__main__":
    unittest.main()
