"""Report span medians and matched global-layer differences within a capture."""

from pathlib import Path
from collections import defaultdict
import json
import statistics as st
import sys


def med(groups, cols):
    for k, rows in sorted(groups.items()):
        print(k, len(rows), *[round(st.median(t[c] for t in rows), 4) for c in cols])


def main(experts, attention):
    fixed = defaultdict(list)
    byshape = defaultdict(list)
    for r in experts:
        if r["label"].endswith("_150000"):
            fixed[r["label"].split("_")[1], r["kind"]].append(r)
        assert r["overlap_pct"] > 90
    med(fixed, "distinct span gap_us mb tb_s adjusted_tb_s overlap_pct".split())
    lookup = {}
    for r in attention:
        key = r["run"], r["step"], r["layer"], r["label"]
        assert key not in lookup
        lookup[key] = r
        byshape[r["n"], r["tokens"]].append(r)
    assert len(lookup) * 4 == len(experts)
    med(byshape, "chunks refills span loops dispatch tb".split())
    print("per-core refill marks", 2 * sum(r["refills"] for r in attention))
    for small, big in ((65536, 524288), (150000, 300000)):
        diffs = []
        for (run, step, layer, label), low in lookup.items():
            if label != f"trace1/bench_5x8_{small}":
                continue
            high = lookup[run, step, layer, f"trace1/bench_5x8_{big}"]
            chunks = high["chunks"] - low["chunks"]
            usec = high["span"] - low["span"]
            extra = high["dispatch"] - low["dispatch"]
            assert chunks > 0 and usec > 0
            diffs.append(
                [
                    chunks * 2 * 2 * 2 * 64 * 1024 / 1e6 / usec,
                    100 * extra / usec,
                    usec / chunks,
                ]
            )
        print(
            small,
            big,
            len(diffs),
            *[
                tuple(round(y, 5) for y in (min(x), st.median(x), max(x)))
                for x in zip(*diffs, strict=True)
            ],
        )


if __name__ == "__main__":
    main(
        *[
            list(map(json.loads, Path(f).read_text().splitlines()))
            for f in sys.argv[1:3]
        ]
    )
