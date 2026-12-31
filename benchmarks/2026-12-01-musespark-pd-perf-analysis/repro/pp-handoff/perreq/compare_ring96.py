"""Check CPU TPU-target graph exports and paged-attention result digests.

Run tp_ring96.py and attention_check96.py from each trusted source tree
in identical Python environments. Redirect stdout to the files named in
paths() and attention() below. The script compares pairs, never a digest
between two different test inputs.
"""

import argparse
import json
import re
from pathlib import Path


def paths(root, prefix, q, batch):
    suffix = "b" if (q, batch) in [(8, 3), (8, 4), (8, 5), (4, 8)] else "other"
    return root / f"{prefix}-{q}x{batch}{suffix}.exp"


def graph(root, prefixes, q, batch):
    def load(prefix):
        data = paths(root, prefix, q, batch).read_text().splitlines()
        (d,) = [json.loads(x) for x in data if x.startswith("{")]
        assert d["q"] == q and d["requests"] == batch and d["exported"]
        assert d["total"] == sum(d["sites"].values()) > 0
        return d

    a, b = map(load, prefixes)
    for key in ("rows", "inputs", "dots", "waits"):
        assert a[key] == b[key] and a[key], (q, batch, key)
    assert a["sites"] == {k: 2 * v for k, v in b["sites"].items()}, (q, batch)
    print(
        f"q{q} x{batch}: {a['total']} -> {b['total']}, {sum(b['waits'].values())} waits, {sum(b['dots'].values())} dots"
    )


def attention(root, prefixes, q, d, swa):
    suffix = ("swa" if swa else "att") + ".ref"

    def load(prefix):
        name = root / f"{prefix}-q{q}d{d}.{suffix}"
        rows = name.read_text().splitlines()
        hashes = [r for r in rows if re.match(r"^\d+ .* [a-f0-9]{64}$", r)]
        metrics = [r for r in rows if r.startswith("dense ")]
        assert len(metrics) == len(hashes) == (8 if swa else 4), name
        assert all(i == int(x.split()[0]) for i, x in enumerate(hashes))
        cos = [float(m.split()[2].split("=")[1]) for m in metrics]
        rel = [float(m.split()[3].split("=")[1]) for m in metrics]
        return hashes, metrics, min(cos), max(rel)

    a, b = map(load, prefixes)
    assert a == b, (q, d, swa)
    return len(a[0]), a[2], a[3]


def small(root, prefixes):
    def load(prefix):
        path = root / f"{prefix}.small96"
        rows = path.read_text().splitlines()
        cases = [r for r in rows if r.startswith("case ")]
        assert cases == [f"case {n} {swa}" for n in (1, 2, 3, 5, 6) for swa in (1, 0)]
        hashes = [r for r in rows if re.match(r"^\d+ .* [a-f0-9]{64}$", r)]
        metrics = [r for r in rows if r.startswith("dense ")]
        assert len(metrics) == len(hashes) == 40
        assert [int(x.split()[0]) for x in hashes] == list(range(4)) * 10
        cos = [float(m.split()[2].split("=")[1]) for m in metrics]
        rel = [float(m.split()[3].split("=")[1]) for m in metrics]
        return (
            [x for x in rows if x in cases or x in hashes or x in metrics],
            min(cos),
            max(rel),
        )

    a, b = map(load, prefixes)
    assert a == b
    print("Q8 batches 1,2,3,5,6 40 identical. Min cosine", a[1], "max relative", a[2])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--before", default="kd")
    p.add_argument("--after", default="oi96")
    p.add_argument("--graph-only", action="store_true")
    a = p.parse_args()
    prefixes = (a.before, a.after)
    assert a.before != a.after
    for q, batches in [(8, range(1, 7)), (4, [8, 12])]:
        for b in batches:
            graph(a.root, prefixes, q, b)
    if not a.graph_only:
        small(a.root, prefixes)
        for swa in [False, True]:
            res = [
                attention(a.root, prefixes, q, d, swa) for q in (4, 8) for d in (0, 1)
            ]
            print(
                "SWA" if swa else "global",
                sum(z[0] for z in res),
                "identical. Min cosine",
                min(z[1] for z in res),
                "max relative",
                max(z[2] for z in res),
            )
