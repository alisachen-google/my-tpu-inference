"""Check the selected Muse DFlash2 KV configuration in saved P/D launch inputs.

Run locally. Only the standard-verification, inherited-KV candidate is in scope.
A clean result is a configuration check. It cannot certify weights, computation,
the effective container environment, verification, quality or SA eligibility.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import yaml


MODEL = "muse-spark-open-816b-a42b-nvfp4"
DRAFT = "RadixArk/Muse-Spark-Open-DFlash2"
IDENTITY = f"{MODEL}__dflash__muse-spark-open-dflash2__default-default"
FLAGS_OFF = (
    "SGLANG_TPU_DFLASH_FP8_DRAFT",
    "SGLANG_TPU_DFLASH2_MEGAKERNEL",
    "SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE",
    "SGLANG_TPU_SPEC_BLOCK_VERIFICATION",
)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def reference(directory):
    data = yaml.safe_load((directory / "identities.yaml").read_text())
    entry = data[IDENTITY]["collection"]
    require(entry["engine"] == "sglang" and entry["draft"] == DRAFT, "draft identity")
    for name, value in (
        ("verify", "standard"),
        ("draft_sample", "probabilistic"),
        ("adaptive", False),
        ("topology", "chain"),
    ):
        require(entry[name]["value"] == value, name)
    for name, value, source in (
        ("draft_precision", None, "default"),
        ("draft_kv_cache_dtype", None, "default"),
        ("kv_cache_dtype", "fp8", "explicit"),
    ):
        require(entry[name] == {"value": value, "source": source}, name)
    curve = yaml.safe_load((directory / (IDENTITY + ".yaml")).read_text())
    return curve[MODEL]["thinking_on"]


def off(value):
    return str(value).strip().lower() in {"0", "false"}


def check(configs, curve, decoders, mode):
    """Check declared settings only. Never print or log configuration values."""
    require(type(decoders) is int and decoders > 0, "decoder count")
    require(mode in ("sampled", "simulated"), "mode")
    sides = Counter()
    absent = Counter()
    widths = set()
    pp_layout = 0
    for config in configs:
        args = config["server_args"]
        env = config["runtime_env"]
        role = args["disaggregation_mode"]
        require(role in ("prefill", "decode"), "role")
        sides[role] += 1
        shape = args.get("pp_size", 1), args["tp_size"]
        if role == "prefill":
            require(shape in ((8, 1), (1, 8)), "prefill topology")
        else:
            require(shape == (1, 8), "decode topology")
        require(args.get("speculative_algorithm") == "DFLASH", "algorithm")
        alias = Path(args["speculative_draft_model_path"]).name.lower()
        require(
            alias in ("muse-spark-open-dflash2", "muse-spark-open-dflash2-swa"),
            "unrecognized draft alias",
        )
        require(args["dtype"] == "bfloat16", "model dtype")
        require(args["kv_cache_dtype"] == "fp8_e4m3", "target KV")
        require(
            args["speculative_draft_attention_backend"] == "pallas_tpu_rpa_v3",
            "draft attention backend",
        )
        allowed = {
            "speculative_algorithm",
            "speculative_draft_model_path",
            "speculative_draft_attention_backend",
            "speculative_num_draft_tokens",
        }
        require(
            not any(
                k.startswith("speculative_") and k not in allowed and v is not None
                for k, v in args.items()
            ),
            "speculative override",
        )
        require(
            off(env.get("SGLANG_TPU_DFLASH_FP8_DRAFT")), "explicit FP8 draft disable"
        )
        for name in FLAGS_OFF:
            if name not in env:
                absent[name] += 1
            else:
                require(off(env[name]), name)
        require(
            not any("QUANT" in k and "DRAFT" in k for k in env),
            "unreviewed draft quantization variable",
        )
        if role == "prefill" and shape == (8, 1):
            require(
                str(env.get("SGLANG_RAIDEN_DRAFT_DST_TP")) == "8", "PP draft packing"
            )
            pp_layout += 1
        else:
            require(
                str(env.get("SGLANG_RAIDEN_DRAFT_DST_TP", 0)) == "0",
                "unexpected PP packing",
            )
        width = args["speculative_num_draft_tokens"]
        require(type(width) is int and width in (4, 8), "verify width")
        widths.add(width)
        actual = float(env["SGLANG_SIMULATE_ACC_LEN"])
        expected = -1 if mode == "sampled" else curve[width - 1]
        require(
            math.isfinite(actual) and actual == expected, "acceptance mode or length"
        )
    require(sides == {"prefill": 1, "decode": decoders}, "missing or extra side")
    require(len(widths) == 1, "inconsistent verify width")
    width = widths.pop()
    return dict(
        configs=sum(sides.values()),
        proposals=width - 1,
        reference=curve[width - 1],
        mode=mode,
        inherited_kv="fp8_e4m3",
        pp_layout=bool(pp_layout),
        missing_env_counts=dict(absent),
        eligibility="unverified",
    )


def no_duplicates(items):
    data = dict(items)
    require(len(data) == len(items), "duplicate JSON key")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--golden-dir", type=Path, required=True)
    p.add_argument("--decoders", type=int, required=True)
    p.add_argument("--mode", choices=("sampled", "simulated"), required=True)
    p.add_argument("files", type=Path, nargs="+")
    a = p.parse_args()
    try:
        require(len({f.resolve() for f in a.files}) == len(a.files), "duplicate file")
        cfg = [
            json.loads(f.read_bytes(), object_pairs_hook=no_duplicates) for f in a.files
        ]
        report = check(cfg, reference(a.golden_dir), a.decoders, a.mode)
    except (KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as ex:
        p.exit(1, f"Check failed ({type(ex).__name__}). Review local inputs.\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
