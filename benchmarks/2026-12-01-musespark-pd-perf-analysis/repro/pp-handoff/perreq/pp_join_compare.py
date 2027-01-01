"""Report paired changes versus LPF at the same bound on reprioritization."""

import sys
import json
from pathlib import Path
from collections import defaultdict
import numpy as np


def load(files):
    rows = {}
    for f in files:
        for s in Path(f).read_text().splitlines():
            d = json.loads(s)
            k = d["name"], d["release"], d["limit"], d["policy"]
            assert k not in rows or rows[k] == d
            rows[k] = d
    return rows


def scores(data, reference="lpf"):
    result = defaultdict(list)
    for (n, r, limit, p), d in data.items():
        base = data[n, r, limit, reference]
        assert base["n"] == d["n"] and d["missing"] == base["missing"]
        gain = d["p90"] - base["p90"]
        elapsed = 100 * (base["elapsed"] / d["elapsed"] - 1)
        waits = [(d[w] or 0) - (base[w] or 0) for w in ["wait90", "wait99"]]
        result[limit, p, r].append(
            (
                n,
                gain,
                elapsed,
                *waits,
                d["outside"],
                100 * d["changed"] / (d["opp"] or 1),
            )
        )
    return result


def display(data, reference="lpf"):
    v = scores(data, reference)
    for limit, p in sorted({(limit, p) for limit, p, r in v}):
        a = []
        for r in ["continuous", "first", "snapshot", "admit", "queue"]:
            if (limit, p, r) not in v:
                continue
            b = [x[1:] for x in v[limit, p, r]]
            a.extend(b)
        if not a:
            continue
        x = np.array(a)
        print(
            limit,
            p,
            len(x),
            int((x[:, 0] > 0).sum()),
            " ".join(
                f"{np.median([z[1] for z in v[limit, p, r]]):+.2f}"
                for r in ["continuous", "first", "snapshot", "admit", "queue"]
                if v.get((limit, p, r))
            ),
            *[
                round(t, 2)
                for t in (
                    np.min(x[:, 0]),
                    *np.median(x[:, 1:], axis=0),
                    np.max(x[:, 3]),
                )
            ],
        )


if __name__ == "__main__":
    display(load(sys.argv[2:]), sys.argv[1])
