import json
import tempfile
import unittest
from pathlib import Path

from vacancy29 import client_keys


class TestRoundedTimes(unittest.TestCase):
    def test_drop_complete_colliding_sessions_only(self):
        t = 1_800_000_000_000_000_000
        self.assertEqual(t / 1e9, (t + 1) / 1e9)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "profiles"
            samples = [(t, "a"), (t + 1, "b"), (t + 500, "b"),
                       (t + 2000, "a"), (t + 3000, "c")]
            path.write_text("".join(
                json.dumps({"metadata": {"request_start_ns": n, "x_correlation_id": k}})
                + "\n" for n, k in samples
            ))
            with self.assertRaises(ValueError):
                client_keys(path)
            keys, dropped = client_keys(path, exclude_collisions=True)
            self.assertEqual(dropped, {n / 1e9 for n, k in samples if k != "c"})
            self.assertEqual(set(keys) - dropped, {(t + 3000) / 1e9})
