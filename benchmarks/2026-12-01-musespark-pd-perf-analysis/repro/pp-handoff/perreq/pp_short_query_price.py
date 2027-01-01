"""Compare partial global 512-row query slices using static regions.
The estimate amortizes a two-head transition shared by neighboring ranges.
All-path program size and projected branch work count different things.
"""

import csv
import sys
from pathlib import Path
import numpy as np
from tp_bundles109 import read, metrics


def regions(folder, width):
    data = read(folder, "*RPAm*final_bundles.txt")
    blocks = []
    i = 0
    for j, (_, text) in enumerate(data):
        if "sbr." not in text:
            continue
        m = metrics(data[i : j + 1])
        i = j + 1
        if m["exp"] > 0:
            blocks.append(m)
        if m["exp"] == 4096:
            break
    full = blocks[-1]
    assert full["mat"] == 1664 and full["exp"] == 4096
    partial = sum(v["bundles"] for v in blocks[:-1])
    assert sum(v["exp"] for v in blocks[:-1]) == 4096 // 512 * (512 - width)
    return len(data), full["bundles"], partial


def weight(table, n):
    r = np.load(table / (n + ".rows.npz"))
    i, p, w = r["rows"].T
    mask = r["x"][i, 2] <= 512
    assert np.all(w[mask] <= 512) and np.all(w[mask] > 0)
    return np.bincount((w[mask] - 1) // 64, weights=(p[mask] + 1) // 1024, minlength=8)


def estimate(freq, width, full, part):
    u = np.arange(64, 513, 64)
    live = ((u + width - 1) // width) * width
    v = np.full(8, full, dtype=float)
    if width < 512:
        m = live < 512
        v[m] = part * live[m] / (512 - width)
    return np.dot(freq, v), np.dot(freq, live)


def compare(pairs, experiments):
    cols = None
    for width, folder in pairs:
        size, full, part = regions(folder, width)
        if width == 512:
            base = full
        for n in list(experiments) + ["pooled"]:
            freq = (
                experiments[n]
                if n != "pooled"
                else np.sum(list(experiments.values()), axis=0)
            )
            weighted, semantic = estimate(freq, width, full, part)
            row = dict(
                run=n,
                width=width,
                all_bundles=size,
                clear_full=full,
                clear_partial=part,
                unmasked_blocks=int(freq.sum()),
                relative_dot_work=round(semantic / (freq.sum() * 512), 6),
                relative_branch_estimate=round(weighted / (freq.sum() * base), 6),
            )
            if cols is None:
                cols = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                cols.writeheader()
            cols.writerow(row)


if __name__ == "__main__":
    table = Path(sys.argv[1])
    experiments = {n: weight(table, n) for n in sys.argv[6:]}
    compare(list(zip((512, 256, 128, 64), map(Path, sys.argv[2:6]))), experiments)
