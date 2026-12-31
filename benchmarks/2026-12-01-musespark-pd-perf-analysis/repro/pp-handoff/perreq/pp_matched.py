"""Verify a PP relay/weight-release factorial from filtered server and client logs.

Pass arm names in order control, relay, release, combined, or provide
--natural for a separate control, release and combined set. Never emits
sample identifiers, content or digests. Set PYTHONPATH to the sibling
static/ directory containing metrics.py and run from the local, private collection directory.
"""

from pathlib import Path
import argparse
import collections
import gzip
import re

import metrics as m


def allocation(name, release):
    data = collections.defaultdict(dict)
    patterns = {
        "layers": r"stage prepared: layers (\d+)\.\.(\d+)",
        "released": r"Muse PP prefill layers \[(\d+), (\d+)\) freed (\d+) bytes",
        "reserve": r"Reserving ([0-9.]+) GB of the KV budget",
        "estimate": r"Use sliding window memory pool. full_layer_tokens=(\d+), swa_layer_tokens=(\d+)",
        "full": r"Full KV Cache is allocated.*?#tokens: (\d+)",
        "swa": r"SWA KV Cache is allocated.*?#tokens: (\d+)",
        "available": r"Memory pool end. avail mem=([\d.]+) GB",
    }
    with gzip.open(Path("stall", name + ".prefill.gz"), "rt", errors="ignore") as src:
        for line in src:
            rank = re.search(r" PP(\d+) ", line[:100])
            if not rank:
                continue
            rank = int(rank[1])
            for k, p in patterns.items():
                found = re.search(p, line)
                if found:
                    v = found.groups()
                    before = data[rank].setdefault(k, v)
                    # The local estimate precedes the all-rank MIN and
                    # the final stage logs the draft pool separately.
                    if k == "available":
                        data[rank][k] = v
                    elif k != "estimate":
                        assert before == v, (rank, k, before, v)
    assert set(data) == set(range(8))
    print(name)
    start = 0
    full, swa, limits = set(), set(), []
    for r in range(8):
        row = data[r]
        lo, hi = map(int, row["layers"])
        assert lo == start and hi >= lo
        start = hi + 1
        assert ("released" in row) == release
        size = 0
        if release:
            begin, end, size = map(int, row["released"])
            assert (begin, end) == (lo, hi + 1) and size > 0
        f, w = map(int, row["estimate"])
        limits.append((f, w))
        full.add(int(row["full"][0]))
        swa.add(int(row["swa"][0]))
        print("rank", r, lo, hi, size, *row["reserve"], f, w, *row["available"])
    assert len(full) == len(swa) == 1 and start == 62
    a, b = next(iter(full)), next(iter(swa))
    assert a <= min(v[0] for v in limits) and b <= min(v[1] for v in limits)
    print("actual", a, b)
    return a, b


def measure(names, natural):
    assert len(names) == (3 if natural else 4)
    groups = [m.load(n) for n in names]
    visits = m.groups["cold"] + m.groups["repeat"]
    assert len(visits) == 6
    for i, (name, group) in enumerate(zip(names, groups)):
        m.validate(group, ["warmup", *visits])
        allocation(name, i >= len(names) - 2)
        for k in visits:
            for pos, req in group[k]["rows"].items():
                ref = groups[0][k]["rows"][pos]
                assert (ref["prompt"], ref["isl"]) == (req["prompt"], req["isl"])
                if not natural:
                    assert req["osl"] == 256 and req["finish"] == "length"
        for lbl, scope in [("all", visits), ("repeats", visits[1:])]:
            v = m.metrics(group, scope, chips=8)
            print(
                lbl,
                *[
                    v[k]
                    for k in ("n", "isl", "osl", "seconds", "tpc", "opc", "mean_ttft")
                ],
            )
            if natural:
                print("score", v["right"], v["cut"], v["total"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("names", nargs="+")
    cli.add_argument("--natural", action="store_true")
    args = cli.parse_args()
    measure(args.names, args.natural)
