import json
import statistics
import sys
from collections import defaultdict


def view(file):
    b = {}
    d = defaultdict(dict)
    for row in map(json.loads, open(file)):
        name = row["run"]
        if row["mode"] == "base":
            b[name] = row
            continue
        label = (row["mode"], row["conditional"], row["weight"])
        d[label][name] = row
    rows = []
    for label, z in d.items():
        if len(z) != len(b):
            continue
        drops = [
            round((1 - z[k]["incoming"] / b[k]["incoming"]) * 100, 3) for k in sorted(b)
        ]
        large = [b[k]["large"] - z[k]["large"] for k in sorted(b)]
        rows.append((round(statistics.mean(drops), 3), label, drops, large))
    print(file, "tests", len(rows), "runs", list(sorted(b)))
    for row in sorted(rows, reverse=True)[:8]:
        print(*row)


for f in sys.argv[1:]:
    view(f)
