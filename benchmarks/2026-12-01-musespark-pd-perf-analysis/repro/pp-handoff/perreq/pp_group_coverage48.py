"""Bound the PP8 steps that use smaller query groups in draft #83.

Run from the private directory containing stall/. Only aggregate counters are
emitted. A compiled 16-slot extend can have one live request. For packed
batches we know the live request count and the sum of new tokens. Bound the
number of steps on which at least one request has a shorter attention loop
across *all* positive integer splits of the sum. The bounds give affected
step time, not time saved. They exclude changes in code layout or overhead
when the arithmetic is unchanged.
"""

import argparse
import csv
import sys
from functools import lru_cache
from pathlib import Path

from pp_dispatch30 import stages
from pp_shape43 import align, load_details

GLOBAL = 1024
WINDOW = 512
LIMIT = 2048
OLD = 256
NEW = 64


def work(length, block, group):
    """Count query rows for one visit to each block, excluding KV multiplicity."""
    if length < 1 or block % group:
        raise ValueError("invalid query length or tile")
    full, tail = divmod(length, block)
    if not tail:
        return length
    groups = block // group
    if groups >= 4 and 2 * tail <= block:
        return full * block + (-(-tail // group)) * group
    return (full + 1) * block


def shorter(length, blocks):
    return any(work(length, b, NEW) < work(length, b, OLD) for b in blocks)


@lru_cache(maxsize=None)
def possibilities(count, blocks):
    """Two bit sets of totals up to LIMIT with zero and at least one hit."""
    if count == 0:
        return 1, 0
    no, yes = possibilities(count - 1, blocks)
    a, b = 0, 0
    for length in range(1, LIMIT + 1):
        if shorter(length, blocks):
            b |= (no | yes) << length
        else:
            a |= no << length
            b |= yes << length
    mask = (1 << (LIMIT + 1)) - 1
    return a & mask, b & mask


def bounds(rows, count, tokens, slots=16, blocks=(GLOBAL, WINDOW)):
    if not (1 <= count <= slots and count <= tokens <= rows):
        raise ValueError("expected one or more new tokens per live request")
    if rows > LIMIT or slots == 1:
        return False, False
    no, yes = possibilities(count, blocks)
    bit = 1 << tokens
    if not (no | yes) & bit:
        raise ValueError("no decomposition")
    return not (no & bit), bool(yes & bit)


def summarize(data, slots=16):
    groups = {
        "all": [],
        "compiled_short": [],
        "one_live_short": [],
        "packed_short": [],
    }
    modes = (
        ("global", (GLOBAL,)),
        ("window", (WINDOW,)),
        ("either", (GLOBAL, WINDOW)),
    )
    for name, _ in modes:
        for side in ("certain", "possible"):
            for part in ("all", "single", "packed"):
                groups[f"{name}_{side}_{part}"] = []
    for rows, count, new, _, _, service, _ in data:
        groups["all"].append(service)
        if rows <= LIMIT and slots > 1:
            groups["compiled_short"].append(service)
            groups["one_live_short" if count == 1 else "packed_short"].append(service)
        part = "single" if count == 1 else "packed"
        for name, blocks in modes:
            hits = bounds(rows, count, new, slots, blocks)
            for side, hit in zip(("certain", "possible"), hits):
                if hit:
                    groups[f"{name}_{side}_all"].append(service)
                    groups[f"{name}_{side}_{part}"].append(service)
    baseline = sum(groups["all"])
    if baseline <= 0:
        raise ValueError("empty window")
    for name, values in groups.items():
        yield {
            "group": name,
            "steps": len(values),
            "pct_steps": round(100 * len(values) / len(groups["all"]), 4),
            "p0_seconds": round(sum(values), 5),
            "pct_p0_service": round(100 * sum(values) / baseline, 4),
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("--slots", type=int, default=16)
    args = ap.parse_args()
    g, info = load_details(stages(args.name), Path("stall", args.name + ".prefill.gz"))
    rows = list(summarize(align(g, info, GLOBAL), args.slots))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
