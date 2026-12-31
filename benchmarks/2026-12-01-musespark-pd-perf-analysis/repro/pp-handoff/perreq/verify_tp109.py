"""Validate TP_AOT_DEC31.csv and print the direct comparisons."""

import csv
import sys
from pathlib import Path


def verify(data):
    x = {}
    for row in data:
        f = [v for v in row if v not in ("variant", "scope") and row[v]]
        row.update({k: int(row[k]) for k in f})
        if row["scope"] != "all":
            continue
        k = row["variant"], row["query"], row["requests"]
        assert k not in x
        x[k] = row
    assert len(x) >= 24
    for q, n in [(8, k) for k in range(1, 7)] + [(4, 8), (4, 12)]:
        a, b, c = [x[v, q, n] for v in ("base", "106", "110")]
        for k in ("rows", "mat", "prep", "exp", "dma_granules", "waits"):
            assert a[k] != "" and a[k] == b[k] == c[k], (n, q, k)
        for k in ("rotate", "combine"):
            assert a[k] == c[k] < b[k]
        assert a["dma"] > b["dma"] == c["dma"]
        assert b["bundles"] > a["bundles"] > c["bundles"]
        assert c["stride2"] > b["stride2"]
        print(
            q,
            n,
            *[r["bundles"] for r in (a, b, c)],
            *[f"{100 * (c['bundles'] / r['bundles'] - 1):.2f}%" for r in (b, a)],
        )

    def pick(v, scope, i):
        (d,) = [
            r
            for r in data
            if r["variant"] == v
            and r["query"] == 8
            and r["requests"] == 4
            and r["scope"] == scope
            and r["index"] == i
        ]
        return d

    layers = [pick(v, "attention", 203) for v in ["base", "106", "110"]]
    for d in layers:
        assert (d["branches"], d["mat"], d["exp"], d["waits"], d["dma_granules"]) == (
            1,
            768,
            1536,
            12,
            98304,
        )
    assert [d["dma"] for d in layers] == [96, 48, 48]
    assert [d["bundles"] for d in layers] == [3118, 4065, 3124]
    assert [d["rotate"] for d in layers] == [0, 3072, 0]
    for v in ("base", "94", "96", "98", "102"):
        p4 = pick(v, "expert", 193)
        assert (p4["mat"], p4["prep"], p4["dma"], p4["waits"]) == (192, 1728, 32, 2)
    print(len(x), "programs checked")


if __name__ == "__main__":
    with Path(sys.argv[1]).open() as f:
        verify(list(csv.DictReader(f)))
