"""Summarize matched checkpoint host times for a reconstructed tree."""

import argparse
import json
from pathlib import Path

import numpy as np


def read(f, n):
    data = []
    with f.open() as src:
        for line in src:
            if line.startswith("{"):
                row = json.loads(line)
                assert row["i"] == len(data)
                h = row["h"]
                assert h % 256 == 0 and h <= max(0, row["p"] - 2047) // 256 * 256
                assert row["depth"] >= int(h > 0) + row["cuts"]
                assert row["depth"] == 0 or h
                data.append(row)
    assert len(data) == n
    ts = np.array([x["ms"] for x in data])
    assert ts.shape == (n, 4, 2) and (ts > 0).all() and np.isfinite(ts).all()
    return ts, np.asarray([[x[k] for k in ["p", "o", "h", "depth"]] for x in data])


def show(a):
    rng = np.random.default_rng(a.seed)
    population = a.population or [1] * len(a.logs)
    assert len(population) == len(a.logs) and min(population) > 0
    cumulative = 0
    timing = 0
    allrows = []
    differences = []
    for name, num in zip(a.logs, population, strict=True):
        times, rows = read(name, a.count)
        w = num / sum(population)
        timing += times.mean(0) * w
        delta = times[:, 0:1, :] - times[:, 1:, :]
        inc = times[:, 2] - times[:, 3]
        diff = np.column_stack((delta.sum(2), inc.sum(1)))
        ids = rng.integers(len(rows), size=(5000, len(rows)))
        cumulative += w * diff[ids].mean(1)
        differences.append(diff)
        allrows.append(rows)
        print(
            name.name,
            "mean",
            times.sum(2).mean(0).round(4).tolist(),
            "paired saving",
            diff.mean(0).round(4).tolist(),
        )
    hd = np.concatenate(allrows)
    dv = np.concatenate(differences)
    print("weighted ms", timing.sum(1).round(4).tolist(), timing.round(4).tolist())
    print(
        "95% interval on mean",
        np.percentile(cumulative, [2.5, 97.5], axis=0).round(4).tolist(),
    )
    print(
        "raw paired median",
        np.median(dv, axis=0).round(4).tolist(),
        "improved",
        (dv > 0).sum(0).tolist(),
    )
    for word, mask in [
        ("cold", hd[:, 2] == 0),
        ("held", hd[:, 2] > 0),
        ("short", hd[:, 0] < 32768),
        ("long", hd[:, 0] >= 262144),
        ("long_shallow", (hd[:, 0] >= 262144) & (hd[:, 3] < 5)),
        ("long_deep", (hd[:, 0] >= 262144) & (hd[:, 3] >= 16)),
        ("shallow", (hd[:, 3] > 0) & (hd[:, 3] < 5)),
        ("deep", hd[:, 3] >= 16),
    ]:
        if mask.any():
            print(
                word,
                int(mask.sum()),
                "mean",
                dv[mask].mean(0).round(4).tolist(),
                "median",
                np.median(dv[mask], axis=0).round(4).tolist(),
            )
    print(
        "depth P50/75/90/95/99/max among hits",
        np.percentile(hd[hd[:, 2] > 0, 3], [50, 75, 90, 95, 99, 100]).round(2).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", type=Path, nargs="+")
    p.add_argument("--population", type=int, nargs="+")
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--seed", type=int, default=3195)
    show(p.parse_args())
