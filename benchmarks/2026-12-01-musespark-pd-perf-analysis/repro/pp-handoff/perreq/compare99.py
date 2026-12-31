"""Check full TP target graph sites and matched attention outputs.

Use tp_ring96.py on the parent and candidate checkouts. Save one JSON
line per file as in compare_ring96.paths. Use attention_check99.py with
--dynamic --reference --count 9 --batch N --layout L on both sources.
"""

import argparse
import json
import re
from pathlib import Path

from compare_ring96 import paths


def graph(base, root, q, batch):
    def read(path):
        (x,) = [
            json.loads(s) for s in path.read_text().splitlines() if s.startswith("{")
        ]
        assert x["q"] == q and x["requests"] == batch and x["exported"]
        return x

    a = read(paths(base, "oi96", q, batch))
    b = read(paths(root, "oi99", q, batch))
    for key in ("dots", "waits", "rows", "inputs"):
        assert a[key] and a[key] == b[key]
    extra = 15 * 4 if q == 8 and batch >= 4 else 0
    assert b["total"] == a["total"] + extra
    if extra:
        assert a["sites"]["scan.jaxpr.dma_start"] == 240
        assert (
            b["sites"]["cond.branches.dma_start"]
            == a["sites"]["cond.branches.dma_start"] + 300
        )
    else:
        assert a == b
    print(
        q,
        batch,
        a["total"],
        b["total"],
        sum(a["dots"].values()),
        sum(a["waits"].values()),
    )


def check(root, batch, layout):
    def read(label):
        raw = (root / f"{label}-{layout}-{batch}.ref").read_text().splitlines()
        hashes = [s for s in raw if re.match(r"^\d+ .* [a-f0-9]{64}$", s)]
        dense = [s for s in raw if s.startswith("dense ")]
        assert len(hashes) == len(dense) == 9
        assert all(int(s.split()[0]) == i for i, s in enumerate(hashes))
        return hashes, dense

    parent = read("oi96")
    assert read("oi99") == parent
    return len(parent[0]), min(float(s.split()[2].split("=")[1]) for s in parent[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--graph-only", action="store_true")
    args = p.parse_args()
    for q, batch in [(8, b) for b in range(1, 7)] + [(4, 8), (4, 12)]:
        graph(args.before, args.after, q, batch)
    if not args.graph_only:
        cases = [
            check(args.after, n, k)
            for n, k in [(4, "mixed"), (5, "mixed"), (4, "contiguous"), (4, "random")]
        ]
        print(
            "bitwise", sum(n for n, s in cases), "min cosine", min(s for n, s in cases)
        )
