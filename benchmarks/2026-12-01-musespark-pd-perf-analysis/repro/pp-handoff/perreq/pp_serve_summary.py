"""Select aggregate detail for the engineering log. The full grids stay reproducible."""

import csv
import sys
from pathlib import Path


def subset(root, source, keep):
    with (
        (root / (source + ".csv")).open() as src,
        (root / ("view_" + source + ".csv")).open("w") as dst,
    ):
        rows = csv.DictReader(src)
        out = csv.DictWriter(dst, fieldnames=rows.fieldnames, lineterminator="\n")
        out.writeheader()
        for row in rows:
            if keep(row):
                out.writerow(row)


if __name__ == "__main__":
    p = Path(sys.argv[1])
    subset(
        p,
        "full",
        lambda row: (
            row["mode"] == "recorded"
            and row["group"] in {"capacity", "ratio", "routing", "reserve"}
            or row["mode"] == "saturated"
            and row["group"] == "capacity"
        ),
    )
    subset(
        p,
        "ladder",
        lambda row: (
            row["mode"] == "recorded"
            and row["placement"] == "orig"
            and row["cap"] == "4"
            and int(row["budget"]) in (262144, 327680, 655360, 1048576)
            and row["profile"] == "local"
        ),
    )
    subset(
        p,
        "joint",
        lambda row: (
            row["basis"] == "control"
            or row["basis"] == "equal"
            and row["post"] == "rescaled"
            and (
                row["window"] == "16" or row["device"] == "1.0" and row["gaps"] == "1.0"
            )
        ),
    )
    subset(
        p,
        "order",
        lambda row: (
            row["load"] == "1.5" and row["window"] == "16" and row["span"] == "16"
        ),
    )
