"""Select PP8 jobs by total tokens per effective chip in each 50 tok/s P90 bin."""

import csv
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def rows(filename):
    with (ROOT / filename).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def snapshot():
    yield from rows("PP8_HOURS_JAN02.csv")
    for row in rows("PP8_CC76_JAN02.csv"):
        if row["name"].startswith("ex31-pp"):
            yield dict(row, error_drops=row["errors"], cluster="Exos", P="1")


def winners(records):
    bands = defaultdict(list)
    ids = set()
    for row in records:
        if row["job"] in ids:
            raise ValueError(f"Repeated job {row['job']}")
        ids.add(row["job"])
        if Decimal(row["seconds"]) < 3599 or int(row["error_drops"]):
            continue
        p90 = Decimal(row["p90"])
        rate = Decimal(row["total"])
        if not (p90.is_finite() and rate.is_finite() and p90 > 0 and rate > 0):
            raise ValueError(f"Invalid metric for {row['job']}")
        start = int(p90 // 50) * 50
        bands[start].append((-rate, -p90, row["job"], row))
    for start, candidates in sorted(bands.items()):
        for rank, (_, _, _, row) in enumerate(sorted(candidates)[:2], 1):
            yield start, rank, len(candidates), row


def check():
    expected = list(rows("PP8_CURVE_STACKS_JAN02.csv"))
    trees = {r["rev"]: r for r in rows("PP8_TREES_JAN02.csv")}
    for (start, rank, count, row), entry in zip(
        winners(snapshot()), expected, strict=True
    ):
        tree = trees[row["revision"]]
        actual = dict(
            lower=start,
            upper=start + 50,
            rank=rank,
            candidates=count,
            job=row["job"],
            P=row["P"],
            D=row["D"],
            cc=row["cc"],
            cluster=row["cluster"],
            active=row["active"],
            p90=row["p90"],
            total=row["total"],
            output=row["output"],
            commit=tree["commit"],
            pp=tree["pp"],
            tp=tree["tp"],
        )
        for key, value in actual.items():
            if str(value) != entry[key]:
                raise ValueError(f"Mismatch for {row['job']} in {key}")
        print(start, rank, row["job"], row["p90"], row["total"], row["revision"])


if __name__ == "__main__":
    check()
