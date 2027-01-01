"""Check the q8 fourth-to-fifth request region differences in paired traces."""

import json
import statistics
from collections import defaultdict
import sys
from pathlib import Path


def report(paths):
    if not paths:
        raise ValueError("expected one or more pp_tp_regions outputs")
    docs = [json.loads(Path(f).read_bytes()) for f in paths]

    def obs(doc, r):
        return doc[f"trace1/bench_{r}x8_150000"]["middle"]

    def mid(a):
        return round(statistics.median(a), 4)

    def metrics():
        yield "elapsed", lambda d: d["elapsed"]
        for source in ["us", "inclusive", "count"]:
            for key in sorted(
                set().union(*(obs(x, r)[source] for x in docs for r in (4, 5)))
            ):
                yield source + "." + key, lambda d, s=source, k=key: d[s].get(k, 0)

    print("region 4 5 paired_change min_change max_change")
    for key, metric in metrics():
        a, b = [[metric(obs(x, r)) for x in docs] for r in (4, 5)]
        d = [y - x for x, y in zip(a, b, strict=True)]
        print(key, mid(a), mid(b), mid(d), round(min(d), 4), round(max(d), 4))
    g = defaultdict(list)
    for doc in docs:
        for label, value in doc.items():
            if not label.startswith(("trace1/bench_4x8_", "trace1/bench_5x8_")):
                continue
            for rows in value["cores"].values():
                for row in rows:
                    between = [
                        elapsed
                        for start, end, elapsed in row["gaps"]
                        if start == "moe" and end == "smalls_wait"
                    ]
                    if len(between) != 7:
                        raise ValueError("expected 8 tiled layers")
                    g[label.split("_")[1]].append(
                        (between[0], max(between[1:-1]), between[-1], sum(between))
                    )
    print("gaps (first, longest interior, last, sum) in microseconds")
    for key, rows in sorted(g.items()):
        print(
            key,
            len(rows),
            *[
                (round(min(a), 4), mid(a), round(max(a), 4))
                for a in zip(*rows, strict=True)
            ],
        )


if __name__ == "__main__":
    report(sys.argv[1:])
