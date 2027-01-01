import gzip
import tempfile
import unittest
from pathlib import Path

from pp_cache_wait import aggregate, lines


class Intervals(unittest.TestCase):
    def test_roles(self):
        src = [
            (
                "19:01:00",
                "PP4",
                "HiCache write_back free-ahead is off under pipeline parallelism; the copy-ahead window still runs.",
            ),
            (
                "19:01:00",
                "PP4",
                "HiCache write_back copy-ahead: 32768 tokens copied to host ahead of eviction.",
            ),
            (
                "19:01:00",
                "TP0",
                "HiCache write_back copy-ahead: 32768 tokens copied to host ahead of eviction.",
            ),
            (
                "19:01:00",
                "TP4",
                "HiCache write_back free-ahead: acked victims are demoted while fewer than 262144 tokens are free.",
            ),
        ]
        p, u, e = list(aggregate("r", src, 100, 1000))
        self.assertEqual((p["copy"], p["disabled"], p["reserve"]), (32768, 1, 0))
        self.assertIsNone(u["reserve"])
        self.assertEqual(e["reserve"], 262144)
        self.assertIsNone(e["wait_ms"])
        self.assertIsNone(e["init_load_back_tokens"])

    def test_midnight_and_nested_fields(self):
        log = "Cache wait diag over 60s: ack_wait 7 / 99 ms, sync_wait 2 / 31 ms, init_load_back 3 / 45 ms; tokens: init_load_back 32768, backup_sync 9000; stages ms: other 3400; sync backups: larger_than_window 3 / 8064 tok, past_window 1 / 936 tok"
        stamps = (
            "23:59:57",
            "00:00:00",
            "00:00:01",
            "00:00:59",
            "00:01:00",
            "00:01:01",
        )
        src = [(s, "PP0", log) for s in stamps]
        (r,) = aggregate("s", src, 86340, 60)
        self.assertEqual((r["complete_intervals"], r["wall"]), (2, 120))
        self.assertEqual((r["ack_wait_ms"], r["sync_wait_ms"]), (198, 62))
        self.assertEqual(
            (r["init_load_back_tokens"], r["backup_sync_tokens"]), (65536, 18000)
        )
        self.assertEqual(
            (r["larger_than_window_n"], r["larger_than_window_tok"]), (6, 16128)
        )
        self.assertEqual(r["reason_tokens"], 18000)

    def test_gzip_async_ack_time_is_not_wait_duration(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test.gz"
            with gzip.open(p, "wt") as f:
                f.write("other\n")
                for count, ms in ((10, 130), (30, 170)):
                    f.write(
                        f"[2026-12-01 00:02:01 PP10 PID43] HiCache copy-ahead over 60s: 4 copies issued (8192 tokens), {count} acked after {ms} ms mean, 211 ms longest; in flight now 8 (8192 tokens); 1 evictions waited for 2 window copies (12 ms)\n"
                    )
            (x,) = aggregate("r", lines(p), 1, 3600)
        self.assertEqual(x["rank"], "PP10")
        self.assertEqual(x["weighted_ack_age_ms"], 160)
        self.assertEqual((x["wait_evicts"], x["wait_copies"], x["wait_ms"]), (2, 4, 24))
        self.assertEqual((x["max_age_ms"], x["ahead_tokens"]), (211, 16384))


if __name__ == "__main__":
    unittest.main()
