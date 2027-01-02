"""Extract paired TPU timings for the eight-group RPA diagnostic from a verified local receipt."""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics as stats
from pathlib import Path

REVISION = "3b448fb9769377b420cd6530ba73bb5107d63283"
DIGEST = "sha256:ec161ff6c86309d203ff240290ea5fb40218b5e8c922a2ac7ccee338fd1f74a1"
SMALL = (
    "short_ctx0_t1024",
    "unaligned_ctx1333_t1024",
    "ragged_multi_req",
    "partial_q_skip_pad_q",
)
LARGE = (
    "ctx131072_q300",
    "ctx131072_q1024",
    "ctx524288_q1024",
    "ctx131072_q4096",
    "ctx131072_q8192",
)
HEADER = re.compile(
    r"^baseline=(\d+) rolled=(\d+) groups=(\d+) rounds=(\d+) iters=(\d+)$"
)


def parse(raw, name):
    rows = []
    block = None
    for line in raw.decode().splitlines():
        match = HEADER.fullmatch(line)
        if match:
            base, block, groups, rounds, iters = map(int, match.groups())
            if (base, groups, rounds, iters) != (1024, 8, 6, 6):
                raise ValueError("measurement settings")
            continue
        if not line.startswith("{"):
            continue
        row = json.loads(line)
        if "case" not in row:
            continue
        cos = row["min_cos"]
        err = row["max_abs"]
        fp = row["f32_cos"]
        case = row["case"]
        if block is None or not all(math.isfinite(z) for z in [cos, err]) or err < 0:
            raise ValueError("invalid error metrics")
        if case in SMALL and (
            not isinstance(fp, list)
            or len(fp) != 2
            or not all(math.isfinite(x) for x in fp)
        ):
            raise ValueError("missing FP32 reference")
        if case in LARGE and fp is not None:
            raise ValueError("unexpected reference")
        passed = (
            row["kv_exact"]
            and err < 0.05
            and cos > 0.9995
            and (fp is None or min(fp) > 0.995)
        )
        if row["passed"] != passed:
            raise ValueError("acceptance mismatch")
        info = {
            "job": name,
            "revision": REVISION,
            "rolled_bkv": block,
            "case": case,
            "kv_bytes_equal": row["kv_exact"],
            "output_equal": row["output_exact"],
            "max_abs": err,
            "min_cos": cos,
            "f32_baseline": fp[0] if fp else "",
            "f32_rolled": fp[1] if fp else "",
            "passed": passed,
        }
        for j, (x, y) in enumerate(
            zip(row.get("baseline_ms", []), row.get("rolled_ms", []), strict=True)
        ):
            if not all(math.isfinite(v) and v > 0 for v in (x, y)):
                raise ValueError("bad times")
            info["base_ms_" + str(j + 1)] = x
            info["rolled_ms_" + str(j + 1)] = y
        if case in LARGE:
            a, b = row["baseline_ms"], row["rolled_ms"]
            if len(a) != 6 or len(b) != 6:
                raise ValueError("short timing")
            delta = [100 * (x / y - 1) for x, y in zip(a, b, strict=True)]
            info.update(
                base_median_ms=stats.median(a),
                rolled_median_ms=stats.median(b),
                paired_speed_pct=stats.median(delta),
                faster_rounds=sum(i > 0 for i in delta),
                first_speed_pct=stats.median(delta[::2]),
                second_speed_pct=stats.median(delta[1::2]),
            )
        rows.append(info)
    return rows


def check(stem, *, include_rejected=False):
    def file(suffix):
        return Path(str(stem) + "." + suffix).read_bytes()

    raw = file("log")
    meta = json.loads(file("collected"))
    r = json.loads(file("receipt"))
    rejected = meta["phase"] == "Failed" and include_rejected
    if (
        meta["phase"] != ("Failed" if rejected else "Succeeded")
        or meta["terminated"]["exitCode"] != int(rejected)
        or not meta["image"].endswith("@" + DIGEST)
        or meta["receipt"] != r
        or meta["placement"] != json.loads(file("placement"))
        or r["name"] != stem.name
    ):
        raise ValueError("unverified completion")
    if (
        hashlib.sha256(raw).hexdigest() != meta["log_sha256"]
        or hashlib.sha256(file("dry")).hexdigest() != r["sha"]
        or not r["image"].endswith("@" + DIGEST)
    ):
        raise ValueError("artifact mismatch")
    if (
        not raw.startswith(f"PLACEMENT {REVISION} {stem.name}\n".encode())
        or raw.count(b"BEGIN_MEASURE") != 1
        or raw.strip().endswith(b"END_MEASURE") == rejected
        or b"Traceback" in raw
    ):
        raise ValueError("incomplete timing")
    rows = parse(raw, stem.name)
    if [(r["rolled_bkv"], r["case"]) for r in rows] != [
        (blk, case) for blk in (1024, 1536) for case in SMALL + LARGE
    ] or any(not row["passed"] for row in rows) != rejected:
        raise ValueError("invalid shape grid or correctness")
    # The shell stops on a failed case group. Retain a complete negative
    # result only if all timings were printed and the prior group passed.
    if rejected and any(not row["passed"] for row in rows if row["rolled_bkv"] == 1024):
        raise ValueError("unexpected second group after earlier failure")
    for row in rows:
        row["job_phase"] = meta["phase"]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stem", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--include-rejected",
        action="store_true",
        help="Preserve a complete failed diagnostic as negative evidence",
    )
    args = parser.parse_args()
    rows = check(args.stem, include_rejected=args.include_rejected)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[-1]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(
            r["rolled_bkv"],
            r["case"],
            r["kv_bytes_equal"],
            r["output_equal"],
            round(r.get("paired_speed_pct", 0), 2),
            r.get("faster_rounds", ""),
        )


if __name__ == "__main__":
    main()
