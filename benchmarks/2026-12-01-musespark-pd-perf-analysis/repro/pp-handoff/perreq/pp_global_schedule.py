"""Compare matched compile-time regions in 62-layer TP8 global attention.

The region at a backedge includes nested branches. For a loop containing
dispatch branches use the straight-line prefix only. For a loop with just
the backedge report the whole loop. Preserve the scope in the output.
Timings and cache hit rates cannot be inferred from these counts.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

FIELDS = ("mat", "prep", "exp", "waits", "dma", "dma_granules")


def select(report, q):
    result = [("program", "body", report["full"])]
    counts = {6: 0, 12: 0, 4: 0}
    for loop in report["loops"]:
        body = loop["body"]
        scope = "prefix" if body["branches"] > 1 else "body"
        block = loop[scope]
        n = block["waits"]
        if n not in counts or block["exp"] != n * 16 * q:
            continue
        if block["mat"] != n * q * 8 or block["prep"] != n * (96 if q == 8 else 64):
            raise ValueError("Unrecognized multiply or preparation count")
        counts[n] += 1
        result.append((f"u{n}.{counts[n]}", scope, block))
    expected = {6: 0, 12: 2, 4: 2} if q == 8 else {6: 15, 12: 1, 4: 1}
    if counts != expected:
        raise ValueError(f"Expected {expected}, got {counts}")
    return result


def compare(q, n, layout, a, b):
    for left, right in zip(select(a, q), select(b, q), strict=True):
        region, scope, before = left
        after = right[2]
        if left[:2] != right[:2] or any(before[k] != after[k] for k in FIELDS):
            raise ValueError(f"Unmatched static work at {region}")
        if region.startswith("u6.") and before != after:
            raise ValueError("Unexpected change to a six-chunk loop")
        x, y = (z["bundles"] for z in (before, after))
        row = dict(
            q=q,
            requests=n,
            layout=layout,
            region=region,
            scope=scope,
            base=x,
            pair=y,
            percent=f"{100 * (y / x - 1):+.3f}",
        )
        for k in ("vmem_spill_refs", "smem_spill_refs"):
            row["base_" + k] = before[k]
            row["pair_" + k] = after[k]
        row.update({k: before[k] for k in FIELDS})
        yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pairs", nargs="+", help="Q,requests,layout,before.json,after.json")
    data = []
    seen = set()
    for spec in p.parse_args().pairs:
        q, n, layout, left, right = spec.split(",")
        if (
            q not in {"8", "4"}
            or layout not in {"layer", "unified", "unified-aligned"}
            or int(n) < 1
        ):
            p.error(f"Bad spec {spec}")
        key = int(q), int(n), layout
        if key in seen:
            p.error(f"Duplicate {key}")
        seen.add(key)
        data.extend(
            compare(
                *key,
                json.loads(Path(left).read_text()),
                json.loads(Path(right).read_text()),
            )
        )
    writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)


if __name__ == "__main__":
    main()
