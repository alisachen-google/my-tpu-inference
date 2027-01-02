"""Extract aggregate TPU timings from archived single-host diagnostic stdout.

Use --mode reference for the corrected benchmark. The original benchmark exited
successfully even when the SPTP kernel failed. Keep this particular error
as a missing value in historical data. Reject it on a corrected build.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import re

Q = (1024, 2048, 4096, 8192)
PREFIX = (8192, 65536, 131072, 262144, 524288)
BASE = (
    "sptp_rpa_prepared",
    "sptp_kernel_only",
    "pp_g2_bkv1024",
    "pp_g2_bkv1536",
    "pp_g2_bkv1024_layer8",
)
ROLLED = "pp_g2_bkv1536_kvl"
VERIFY = re.compile(
    r"^\[PASS\] (\w+) blocks=\((\d+), (\d+)\) groups=(\d+) kv_exact=True"
    r" \| P2_vs_P1 max=([\d.e+-]+) rel=([\d.e+-]+) cos=([\d.e+-]+)"
    r"(?: \| vs_f32 max=([\d.e+-]+) rel=([\d.e+-]+) cos=([\d.e+-]+))?"
    r"(?: \| P1=([\d.]+)ms P2=([\d.]+)ms speedup=[\d.]+x)?$"
)


def read(folder, name):
    receipt = json.loads((folder / (name + ".collected")).read_bytes())
    rec = receipt["receipt"]
    deploy = receipt["deploy"]
    term = deploy["container_state"]["terminated"]
    buf = (folder / (deploy["pod"] + ".log")).read_bytes()
    if (
        hashlib.sha256(buf).hexdigest() != receipt["log_sha256"]
        or rec["name"] != name
        or deploy["name"] != name
        or term["exitCode"] != 0
        or deploy["restarts"] != 0
        or not deploy["image"].endswith(rec["image"].split("@")[1])
    ):
        raise ValueError("Receipt or image mismatch")
    txt = buf.decode()
    head = f"START_PLACEMENT_CHECK {rec['revision']} {name}"
    if (
        txt.count(head) != 1
        or txt.count("BEGIN_MEASURE") != 1
        or not txt.strip().endswith("END_MEASURE")
    ):
        raise ValueError("Missing run boundaries")
    return dict(
        job=name,
        revision=rec["revision"],
        started=term["startedAt"],
        finished=term["finishedAt"],
    ), txt


def sweep(info, txt, qs, corrected):
    rows = {}
    variants = BASE + (ROLLED,) if corrected else BASE
    if "warmup=4 iters=24" not in txt or txt.count("LINEAR SLOPE SUMMARY") != 1:
        raise ValueError("Unexpected benchmark options or missing summary")
    q = None
    for line in txt.split("LINEAR SLOPE SUMMARY")[0].splitlines():
        if m := re.fullmatch(r"q_len = (\d+)", line):
            q = int(m[1])
        if not re.match(r"^\s*\d+\s*\|", line):
            continue
        cols = [x.strip() for x in line.split("|")]
        kv, kind = int(cols[0]), cols[1]
        key = (q, kv, kind)
        if key in rows or kind not in variants:
            raise ValueError(f"Unexpected row {key}")
        if cols[2].startswith("FAILED:"):
            if corrected or kind != "sptp_kernel_only" or "itemsize" not in cols[2]:
                raise ValueError(f"Benchmark failed at {key}")
            rows[key] = None
            continue
        per = float(cols[2])
        low, high = map(float, cols[4].split(".."))
        # Only layer8 times the complete 8-group attention call. The other
        # variants print a linear extrapolation in the layer column.
        measured = float(cols[3]) if kind.endswith("layer8") else per
        if not math.isfinite(per) or not 0 < low - 0.006 <= measured <= high + 0.006:
            raise ValueError(f"Invalid latency at {key}")
        rows[key] = measured
    if set(rows) != set(itertools.product(qs, PREFIX, variants)):
        raise ValueError("Missing or unexpected shapes")
    for q, kv in itertools.product(qs, PREFIX):
        values = {v: rows[q, kv, v] for v in variants}
        ref = values["sptp_kernel_only"]
        a, b = values["pp_g2_bkv1024"], values["pp_g2_bkv1536"]
        yield {
            **info,
            "q": q,
            "prefix": kv,
            "sptp_prepared_ms": values["sptp_rpa_prepared"],
            "sptp_kernel_ms": ref,
            "sptp_failure": "" if ref else "dtype_itemsize",
            "pp1024_ms": a,
            "pp1536_ms": b,
            "pp1536_over_1024": round(b / a, 5),
            "pp1536_kvl_ms": values.get(ROLLED),
            "pp1024_over_sptp_kernel": round(a / ref, 5) if ref else None,
            "pp1024_8groups_ms": values["pp_g2_bkv1024_layer8"],
        }


def verify(info, txt, block):
    if (
        f"Backend=tpu devices=8 bkv={block} " not in txt
        or "MUSE_PP_RPA_STREAMS_VERIFY_PASS" not in txt
        or "[FAIL]" in txt
    ):
        raise ValueError("Verification incomplete")
    tests = [VERIFY.fullmatch(x) for x in txt.splitlines() if x.startswith("[PASS]")]
    if len(tests) != 10 or not all(tests) or len({x[1] for x in tests}) != 10:
        raise ValueError("Invalid verification samples")
    if (
        sum(x[8] is not None for x in tests) != 8
        or sum(x[11] is not None for x in tests) != 3
    ):
        raise ValueError("Invalid float32 or timing coverage")
    for m in tests:
        if (
            float(m[5]) >= 0.05
            or float(m[7]) <= 0.9995
            or (m[10] and float(m[10]) <= 0.995)
        ):
            raise ValueError(m[1])
        yield {
            **info,
            "global_bkv": block,
            "case": m[1],
            "bq": m[2],
            "actual_bkv": m[3],
            "groups": m[4],
            "kv_exact": 1,
            "p2_p1_max": m[5],
            "p2_p1_rel": m[6],
            "p2_p1_cos": m[7],
            "p2_f32_max": m[8],
            "p2_f32_rel": m[9],
            "p2_f32_cos": m[10],
            "p1_ms": m[11],
            "p2_ms": m[12],
            "p2_over_p1": round(float(m[12]) / float(m[11]), 5) if m[11] else None,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--mode", choices=["historical", "reference", "verify"], required=True
    )
    args = parser.parse_args()
    results = []
    if args.mode == "historical":
        for q in Q:
            info, txt = read(args.folder, f"reda84-q{q // 1024}-1")
            results.extend(sweep(info, txt, [q], False))
    elif args.mode == "reference":
        results.extend(sweep(*read(args.folder, "reda84-ref-1"), Q, True))
    else:
        for job, bkv in (("v1", 1024), ("v15", 1536)):
            results.extend(verify(*read(args.folder, f"reda84-{job}-1"), bkv))
    with args.out.open("w") as f:
        w = csv.DictWriter(f, list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(results)
