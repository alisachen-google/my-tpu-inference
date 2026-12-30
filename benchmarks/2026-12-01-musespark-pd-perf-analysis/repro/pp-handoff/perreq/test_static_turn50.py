"""Consistency checks for the static PP turn report."""

import datetime
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from static_turn50 import stats, timing


class TestTurnAccounting(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.client = Path(td.name, "client.gz")
        self.server = Path(td.name, "server.gz")
        self.base = datetime.datetime(
            2020, 1, 1, tzinfo=datetime.timezone.utc
        ).timestamp()

    def make_client(self, n=24):
        with gzip.open(self.client, "wt") as f:
            for i in range(6):
                phase = "long" + str(i + 1)

                def write(**kw):
                    f.write("PDBENCH " + json.dumps(dict(phase=phase, **kw)))

                write(kind="begin", epoch=self.base + 2 * i + 0.25)
                for j in range(n):
                    write(
                        kind="row",
                        i=j,
                        start=0,
                        end=(j + 1) / 12,
                        osl=1 + j,
                        finish="length" if j == 23 else "stop",
                        score="MMMMMM" if j == 23 else "RRRRRR",
                        ttft=0.03,
                    )
                write(kind="end", epoch=self.base + 2 * i + 2.25, seconds=2, errors=0)
                f.write("\n")

    def test_confined_to_one_turn(self):
        self.make_client()
        spans = timing(self.client)
        with gzip.open(self.server, "wt") as f:

            def line(t, body, stage=0):
                f.write(f"[2020-01-01 00:00:{t:02d} PP{stage} PID999] {body}\n")

            line(1, "Prefill batch, #new-token: 256, #queue-req: 2")
            line(1, "Prefill batch, #new-token: 256, #queue-req: 2", 1)
            line(2, "Prefill batch, #new-token: 128, #queue-req: 1")
            line(3, "[dram-offload-trace] ev=recall_done")
            for _ in range(2):
                line(
                    1,
                    "Recompute diag: rid=sample full_kv_hit=4096 swa_branch=4096 prefix=0 uncached=8192",
                )
            line(
                3,
                "Recompute diag: rid=other full_kv_hit=4096 swa_branch=None prefix=0 uncached=8192",
            )
        m = stats(self.server, spans)
        a, b = m["rounds"][:2]
        self.assertEqual(
            (a["missing"], a["capped"], a["right"], a["max_out"]), (6, 1, 138, 24)
        )
        self.assertEqual(
            (a["server"]["steps"], a["server"]["tokens"], a["server"]["queued"]),
            (1, 256, 1),
        )
        self.assertEqual(a["server"]["full_minus_used"], 4096)
        self.assertEqual(a["server"]["branch_with_zero_used"], 1)
        self.assertEqual(m["ambiguous"]["tokens"], 128)
        self.assertEqual(b["server"]["recall_done"], 1)
        self.assertNotIn("full_minus_used", b["server"])
        self.assertNotIn("sample", json.dumps(m))

    def test_missing_request(self):
        self.make_client(n=23)
        with self.assertRaises(ValueError):
            timing(self.client)


if __name__ == "__main__":
    unittest.main()
