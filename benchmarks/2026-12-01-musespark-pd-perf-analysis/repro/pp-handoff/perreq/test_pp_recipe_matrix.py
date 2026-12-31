import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pp_recipe_matrix import recipe, get_leg, scalar


def fixture():
    pre = {"server_args": {"pp_size": 8, "max_running_requests": 32}, "runtime_env": {}}
    dec = {
        "server_args": {"max_running_requests": 4},
        "runtime_env": {"SGLANG_RAIDEN_DECODE_COPY_MIB": "24"},
    }
    cmd = (
        "run NUM_PREFILL=1 NUM_DECODE=2 ROUTER_TYPE=mini_lb ROUTER_POLICY=session_affinity UNUSED=unlisted PREFILL_CONFIG_SPEC="
        + json.dumps(pre)
        + " DECODE_CONFIG_SPEC="
        + json.dumps(dec)
    )
    row = dict(
        job="example",
        cluster="test",
        cc="64",
        active="12",
        seconds="3600",
        errors="0",
        p90="1",
        tokens_per_active_chip="2",
        output_per_active_chip="3",
        mean_ttft_ms="4",
    )
    return dict(id="example", cmd=cmd), row


def write(folder, index, cap, pod):
    path = (
        Path(folder)
        / "logs"
        / ("x-decode-" + str(index))
        / pod
        / "sglang-server.0.1.gz"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        f.write(
            str(
                dict(
                    radix_eviction_policy="lru",
                    swa_full_tokens_ratio=0.0625,
                    max_running_requests=cap,
                )
            )
        )


class Matrix(unittest.TestCase):
    def test_whitelist(self):
        x = recipe(*fixture())
        self.assertEqual((x["d_cap"], x["d_copy"], x["p_cap"]), ("4", "24", "32"))
        self.assertEqual(x["d_extra"], "")
        self.assertNotIn("unlisted", str(x))
        with self.assertRaises(ValueError):
            scalar("a/b")

    def test_gke(self):
        cfg = dict(
            MUSE_PD_PROFILE="3:8:64",
            MUSE_PD_ARGS_JSON="{}",
            MUSE_PD_ENV_JSON='{"inside":"1"}',
        )
        a, e = get_leg("DECODE_ENV=" + json.dumps(cfg), "DECODE")
        self.assertEqual(
            (a["max_running_requests"], a["speculative_num_draft_tokens"], e["inside"]),
            (3, 8, "1"),
        )

    def test_multiple_attempts(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            write(path, 0, 4, "new")
            write(path, 0, 2, "old")
            write(path, 1, 4, "other")
            self.assertEqual(recipe(*fixture(), path)["d_logs"], 1)
            got = recipe(*fixture(), path, {"new", "other"})
            self.assertEqual((got["d_logs"], got["d_evict"]), (2, "lru"))
            with self.assertRaises(ValueError):
                recipe(*fixture(), path, {"old", "other"})
            with self.assertRaises(ValueError):
                recipe(*fixture(), path, {"old"})

    def test_reject_partial(self):
        job, row = fixture()
        for change in [
            dict(seconds="1200"),
            dict(active="8"),
            dict(errors="1"),
            dict(job="other"),
        ]:
            with self.assertRaises(ValueError):
                recipe(job, {**row, **change})
