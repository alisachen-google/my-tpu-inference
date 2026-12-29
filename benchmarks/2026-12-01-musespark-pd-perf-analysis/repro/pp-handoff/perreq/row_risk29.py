"""Screen admission costs on observed post-warmup decode seconds.

Use only role-correct per-second archives from decoder_balance.series(fused=True).
Fixed request cost is denominated in prompt tokens to compare the two loads.
This estimates associations in already admitted batches, not queueing effects.
"""

import json, os, sys
from statistics import fmean, quantiles
from pathlib import Path
from bisect import bisect_left, bisect_right


def read(name):
    out = []
    for role in ("decode", "decode2"):
        f = Path(os.environ["TMPDIR"]) / (name + "." + role + ".dcost29.json")
        for t, r in json.loads(f.read_bytes()).items():
            if r[2] <= 0 or r[0] < 2 or r[-1] >= 30:
                continue
            tokens = max(0.0, r[1] * (1 - r[3] / r[2]))
            out.append((int(t), r[0], tokens, r[-1]))
    return sorted(out)


def summary(r):
    z = [x[3] for x in r]
    return [
        len(z),
        round(fmean(x[1] for x in r), 2),
        round(fmean(x[2] for x in r) / 1e6, 3),
        round(fmean(z), 3),
        round(quantiles(z, n=10, method="inclusive")[-1], 3),
        round(100 * fmean(y > 12.24 for y in z), 2),
    ]


def auc(data, fn):
    low = sorted(fn(c, t) for _, c, t, x in data if x <= 12.24)
    hi = [fn(c, t) for _, c, t, x in data if x > 12.24]
    return (
        round(
            100
            * fmean(
                (bisect_left(low, x) + bisect_right(low, x)) / 2 / len(low) for x in hi
            ),
            2,
        )
        if low and hi
        else None
    )


def main(n):
    data = read(n)
    if not data:
        return
    mid = (data[0][0] + data[-1][0]) / 2
    test = [r for r in data if r[0] > mid]
    print(n, "test sec rows active_M mean_ms p90_ms over_12.24_pct", *summary(test))
    costs = [
        ("rows", lambda c, t: c),
        ("active", lambda c, t: t),
        ("active+256", lambda c, t: t + c * 262144),
        ("active+512", lambda c, t: t + c * 524288),
        ("active+768", lambda c, t: t + c * 786432),
    ]
    print("AUC", [(k, auc(test, fn)) for k, fn in costs])
    for c in (6, 7, 8, 9, 10):
        group = [r for r in test if c - 0.5 <= r[1] < c + 0.5]
        if len(group) < 20:
            continue
        print("rows", c, *summary(group))
    for b in (4.7, 5.0, 5.2, 5.4, 5.6):
        keep = [r for r in test if r[1] <= 6 or r[1] * 524288 + r[2] <= b * 1e6]
        if len(keep) >= 20:
            print("gate", b, *summary(keep))


if __name__ == "__main__":
    for n in sys.argv[1:]:
        main(n)
