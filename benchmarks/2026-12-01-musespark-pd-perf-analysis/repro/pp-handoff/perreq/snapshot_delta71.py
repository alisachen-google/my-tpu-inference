"""Compare same-worker XPlane instruction counts with verified device medians.

Pairs are labeled by source, not chronological order. The six streams
(two local cores times three steps) share the same profiler capture. Treat
it as one sample. Snapshot counts include launch and profiler overhead.
"""

from pathlib import Path
import argparse
import json
import statistics

FIELDS = {
    "scalar": ("SCALAR_ISSUE",),
    "vector": ("VECTOR_ISSUE",),
    "branches": ("TAKEN_BRANCH",),
    "loads": ("VLD_INSTRUCTION_0", "VLD_INSTRUCTION_1"),
    "stores": ("VST_INSTRUCTION",),
    "smem_reads": ("SMEM_INSTRUCTION_READS",),
    "strided": ("DMA_STRIDED_INSTRUCTION",),
    "bf16_vreg_mm": ("MATMUL_VREG_BF16_MXU_0", "MATMUL_VREG_BF16_MXU_1"),
}


def scalar_totals(v):
    c = v["counters"]
    m = v["measure"]
    if len(c) != 2 or c[0].keys() != c[1].keys() or m["warnings"]:
        raise ValueError("incomplete counter capture")
    s = m["sample_us"]
    if not all(len(s[k]) == 3 for k in ("tc0", "tc1", "core_max")):
        raise ValueError("wrong number of steps")
    slow = [max(a, b) for a, b in zip(s["tc0"], s["tc1"])]
    if slow != s["core_max"] or statistics.median(slow) != m["median_us"]["core_max"]:
        raise ValueError("bad paired median")
    r = {k: sum(d[z] for d in c for z in ks) for k, ks in FIELDS.items()}
    r["device"] = statistics.median(slow)
    if any(x <= 0 for x in r.values()):
        raise ValueError("nonpositive counter")
    return r


def compare(data, previous):
    if {k: v["measure"] for k, v in data.items()} != previous["traces"]:
        raise ValueError("mismatched prior XPlane summary")
    if data.keys() != previous["raw"].keys():
        raise ValueError("shape keys do not match")
    sets = [
        {k.split("/", 1)[1] for k in data if k.startswith(f"trace{a}/")} for a in (1, 2)
    ]
    if not sets[0] or sets[0] != sets[1] or len(data) != 2 * len(sets[0]):
        raise ValueError("incomplete pair")
    result = {}
    names = (
        "kernel",
        "case",
        "rows",
        "layers",
        "global_layers",
        "cfg",
        "qblock_env",
        "expert_groups",
        "overrides",
    )
    for name in sorted(sets[0]):
        keys = ["trace" + str(a) + "/" + name for a in (1, 2)]
        raw = [previous["raw"][k] for k in keys]
        if (
            raw[0].get("pps") != raw[1].get("pps")
            or any(raw[0][k] != raw[1][k] for k in names)
            or raw[0]["case"] != name
        ):
            raise ValueError("mismatched programs")
        if any(not r["traced"] or len(r["step_us_samples"]) != 128 for r in raw):
            raise ValueError("missing wall-time evidence")
        a, b = [scalar_totals(data[k]) for k in keys]
        ratios = {k: 100 * (b[k] / a[k] - 1) for k in a}
        ratios["wall"] = 100 * (
            statistics.median(raw[1]["step_us_samples"])
            / statistics.median(raw[0]["step_us_samples"])
            - 1
        )
        result[name] = ratios
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("prepared", type=Path, help="Directory of snapshots")
    cli.add_argument("baseline", type=Path, help="Directory of paired-step summaries")
    cli.add_argument(
        "prefix", nargs="+", help="Run stem before the 12 or 21 order suffix"
    )
    args = cli.parse_args()
    print("series case order device wall", *FIELDS)
    for prefix in args.prefix:
        ref = None
        for order in ("12", "21"):
            job = prefix + order
            v = json.loads((args.prepared / (job + ".snap")).read_bytes())
            old = json.loads((args.baseline / job / (job + "-1.paired43")).read_bytes())
            rows = compare(v, old)
            if ref is not None and rows.keys() != ref.keys():
                raise ValueError("inconsistent opposite orders")
            ref = rows
            for name, r in rows.items():
                print(
                    prefix,
                    name,
                    order,
                    *[f"{r[k]:.4f}" for k in ("device", "wall", *FIELDS)],
                )


if __name__ == "__main__":
    main()
