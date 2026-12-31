"""Within-run clock jitter and paired two-minute block sensitivity."""

import argparse
from pathlib import Path

import numpy as np

from near105 import collect
from project105 import matched


def confidence(a, n=4000):
    left, right = matched(a, same=False, raw=True)
    # Group both roles on the same local timeline. Keep matches fixed.
    clock = (a[left, 15] - a[:, 15].min()) // 120
    parts = [
        (a[left[clock == g]] - a[right[clock == g]])[:, [6, 4, 5, 13]]
        for g in np.unique(clock)
    ]
    rng = np.random.default_rng(48933)
    draws = []
    for row in rng.integers(len(parts), size=(n, len(parts))):
        sample = np.concatenate([parts[r] for r in row])
        draws.append(np.median(sample, axis=0))
    return len(parts), np.percentile(draws, [2.5, 97.5], axis=0).T.round(3).tolist()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cycles", "clock", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--shift", nargs="+", type=float, default=[])
    z = p.parse_args()
    for name in z.names:
        rows = np.load(z.clock / (name + ".69.npz"))["rows"]
        data = np.load(z.folder / (name + ".offers105.npy"))
        a = np.load(z.folder / (name + ".near105.npy"))
        print(name, *confidence(a), flush=True)
        for shift in z.shift:
            b = collect(rows, data, z.cycles, name, shift)
            print(name, shift, matched(b, same=False), flush=True)
