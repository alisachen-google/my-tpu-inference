"""Compare information available at different times, never a throughput forecast."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def compare(base, cases, sweep):
    expected = {(x["run"], x["worker"], x["ratio"]): x["stats"] for x in rows(base)}
    limits = {(x["run"], x["worker"]): x for x in rows(cases)}
    blocks = defaultdict(dict)
    for x in rows(sweep):
        name, d, r = x["run"], x["worker"], x["ratio"]
        original = expected[name, d, r]
        if x["mode"] == "control":
            assert all(x[k] == v for k, v in original.items())
        assert (
            x["requests"] == original["requests"] and x["actual"] == original["actual"]
        )
        assert x["incoming"] >= limits[name, d][{16: "6614784", 64: "7637760"}[r]]
        key = d, x["mode"]
        assert key not in blocks[name, r]
        blocks[name, r][key] = x
    for (name, r), g in sorted(blocks.items()):
        key = {16: "6614784", 64: "7637760"}[r]
        floor = sum(limits[name, d][key] for d in [0, 1])
        high = sum(limits[name, d]["uncapped_floor"] for d in [0, 1])
        base = sum(expected[name, d, r]["incoming"] for d in [0, 1])
        result = {}
        for m in sorted(set(k[1] for k in g)):
            if not all((d, m) in g for d in [0, 1]):
                continue
            ins = sum(g[d, m]["incoming"] for d in [0, 1])
            large = sum(g[d, m]["large"] for d in [0, 1])
            result[m] = [ins, large, round(100 * (1 - ins / base), 3)]
        yield dict(
            run=name,
            ratio=r,
            unlimited=high,
            relaxed=floor,
            base=base,
            ceiling_pct=round(100 * (1 - floor / base), 3),
            result=result,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "cases", "sweep"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    for rec in compare(a.base, a.cases, a.sweep):
        print(json.dumps(rec))
