"""Check both D replicas and separate the change from the age-only control."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def read(path):
    for line in path.read_text().splitlines():
        yield json.loads(line)


def compare(base, variants):
    ctrl = {(x["run"], x["ratio"], x["worker"]): x["stats"] for x in read(base)}
    groups = defaultdict(dict)
    kinds = set()
    for path in variants:
        for x in read(path):
            key = (x["run"], x["ratio"], x["worker"])
            b = ctrl[key]
            assert x["rules"]["ranks"] > 0 and not x["rules"].get("untagged", 0)
            assert all(x[k] == b[k] for k in ("requests", "actual", "actual_large"))
            label = (
                "age"
                if not x["weight"]
                else "{}-{}-{}-{}".format(
                    x["mode"], x["weight"], x["horizon"], x["conditional"]
                )
            )
            assert label not in groups[key]
            groups[key][label] = x
            kinds.add(label)
    assert "age" in kinds
    for name, ratio in sorted({k[:2] for k in groups}):
        ds = [(name, ratio, r) for r in (0, 1)]
        assert all(set(groups[k]) == kinds for k in ds)
        base_in = sum(ctrl[k]["incoming"] for k in ds)
        age_in = sum(groups[k]["age"]["incoming"] for k in ds)
        rec = dict(
            run=name, ratio=ratio, base=[base_in, sum(ctrl[k]["large"] for k in ds)]
        )
        for label in sorted(kinds):
            ins = sum(groups[k][label]["incoming"] for k in ds)
            large = sum(groups[k][label]["large"] for k in ds)
            rec[label] = [
                ins,
                large,
                round(100 * (1 - ins / base_in), 3),
                round(100 * (1 - ins / age_in), 3),
            ]
        yield rec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("variants", type=Path, nargs="+")
    a = p.parse_args()
    for row in compare(a.base, a.variants):
        print(json.dumps(row))
