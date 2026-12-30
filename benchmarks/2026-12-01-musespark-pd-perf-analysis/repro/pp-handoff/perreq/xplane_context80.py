"""Measure a device context slope from a fixed-shape seed sweep.

Use the references only, not the optimized arms. Same TP8, q8 x 4, eight
layers including two global. Distinct input seeds by case can shift routing.
The scaled slope extrapolates global-depth alone to sixteen global layers.
"""

import argparse
import json
from pathlib import Path
from snapshot_delta71 import compare, scalar_totals


def probe(data, raw):
    compare(data, raw)
    names = [f"trace1/bench_4x8_{n}" for n in (4096, 65536, 150000, 300000)]
    rows = [raw["raw"][n] for n in names]
    for row in rows:
        if not (
            row["rows"] == 32
            and row["layers"] == 8
            and row["global_layers"] == 2
            and row["pps"] == 4098
            and int(row["qblock_env"]) == 256
            and row["cfg"]["rows_per_req"] == 8
            and row["cfg"] == rows[0]["cfg"]
        ):
            raise ValueError("unexpected geometry or changed program")
    times = [scalar_totals(data[n])["device"] for n in names]
    slope = (times[-1] - times[0]) / (4 * (300000 - 4096)) * 1e5
    extra = {}
    for k in ("1_14336_15361_393217", "224000_189000_65500_412000"):
        n = f"trace1/bench_4x8_{k}"
        if raw["raw"][n]["cfg"] != rows[0]["cfg"]:
            raise ValueError("unexpected uneven shape")
        expect = times[0] + (sum(map(int, k.split("_"))) - 4 * 4096) / 1e5 * slope
        extra[k] = round(scalar_totals(data[n])["device"] - expect, 2)
    return dict(
        us=times,
        slope_us_100k=slope,
        scaled_ms_100k=round(slope * 8 / 1000, 5),
        uneven_residual_us=extra,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("snapshots", type=Path)
    p.add_argument("summaries", type=Path)
    p.add_argument("runs", nargs="+")
    args = p.parse_args()
    for job in args.runs:
        data = json.loads((args.snapshots / (job + ".snap")).read_bytes())
        raw = json.loads((args.summaries / job / (job + "-1.paired43")).read_bytes())
        print(job, json.dumps(probe(data, raw)))
