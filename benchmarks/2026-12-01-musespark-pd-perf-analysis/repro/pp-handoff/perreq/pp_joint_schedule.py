"""Compare joint-head global decode loops on the pinned TP8 configuration.

Use reports emitted by tp_bundles109.py. At a dispatch branch, compare the
straight-line prefix up to the first branch. For a loop whose only branch
is the backedge, count the entire body. Region counts can overlap and are
not elapsed times. A 4-request Q8 report is a negative control.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

MATCH = (
    "mat",
    "exp",
    "waits",
    "dma",
    "dma_granules",
    "branches",
    "rotate",
    "combine",
    "stride2",
)


def blocks(d):
    out = []
    for loop in d["loops"]:
        mode = "body" if loop["body"]["branches"] == 1 else "prefix"
        x = loop[mode]
        if x["waits"] == 8 and x["exp"] == 512 and x["mat"] == 512:
            out.append((mode, x))
    return out


def compare(a, b, batch):
    if batch == 4:
        if a != b:
            raise ValueError("Control code or counters changed")
        return [("control", "body", a["full"], b["full"])]
    x, y = blocks(a), blocks(b)
    scopes = [("prefix", 0), ("body", 64), ("prefix", 0)]
    for obs in (x, y):
        if [(s, m["dma"]) for s, m in obs] != scopes:
            raise ValueError("Cannot uniquely identify the three loops")
    out = [("program", "body", a["full"], b["full"])]
    for label, (scope, old), (_, new) in zip(
        ("shared", "inline", "trailing"), x, y, strict=True
    ):
        out.append((label, scope, old, new))
    for label, _, old, new in out:
        changed = [k for k in MATCH if old[k] != new[k]]
        if changed:
            raise ValueError((label, changed))
    return out


def report(directory, src, dst, tag):
    batch = int(tag[1])
    if not tag.startswith("8") or batch not in {1, 2, 3, 4}:
        raise ValueError(tag)
    a, b = (
        json.loads((directory / (p + tag + ".json")).read_text()) for p in (src, dst)
    )
    for name, mode, x, y in compare(a, b, batch):
        b1, b2 = x["bundles"], y["bundles"]
        r = dict(
            tag=tag,
            requests=batch,
            region=name,
            scope=mode,
            base=b1,
            candidate=b2,
            percent=f"{100 * (b2 / b1 - 1):+.3f}",
        )
        for k in ("vmem_spill_refs", "smem_spill_refs", "prep"):
            r["base_" + k] = x[k]
            r["candidate_" + k] = y[k]
        r.update({k: x[k] for k in MATCH})
        yield r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("parent")
    p.add_argument("candidate")
    p.add_argument("tags", nargs="+")
    args = p.parse_args()
    data = [
        r
        for t in args.tags
        for r in report(args.directory, args.parent, args.candidate, t)
    ]
    w = csv.DictWriter(sys.stdout, fieldnames=list(data[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(data)


if __name__ == "__main__":
    main()
