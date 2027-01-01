"""Check load calibration and the one-step effect of each routing change.

The score jump is an estimate only. It may include a poll, credit decay or
other timing effects. Keep all jumps that meet the declared filter.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from pp_feedback_route import Config, module, replay
from pp_peer_carry import load


def measure(folder, data, lib, n):
    e = np.load(folder / (n + ".route.npy"))
    _, y, _, _ = load(data, data, n)
    mask = e[:, -1] >= 0
    idx = e[mask, -1].astype(int)
    np.testing.assert_array_equal(y["p"][idx], e[mask, 4])
    prior = np.load(folder / (n + ".active.npz"))["score"]
    row = dict(run=n, matched=len(e), timed=int(mask.sum()), warmup=int((~mask).sum()))
    for sample, which in (("warm", ~mask), ("timed", mask)):
        for action, label in ((-1, "new"), (1, "move")):
            i = np.flatnonzero(
                which[:-1]
                & (e[:-1, 3] == action)
                & (np.diff(e[:, 0]) <= 35)
                & (e[:-1, 4] > 8192)
            )
            col = 5 + e[i, 2].astype(int)
            jump = (
                (e[i + 1, col] - e[i, col] - 16384)
                / (1.5 if action < 0 else 2.5)
                / e[i, 4]
            )
            stem = sample + "_" + label
            row[stem + "_n"] = len(i)
            for q in (10, 50, 90):
                row[stem + "_q" + str(q)] = (
                    round(float(np.percentile(jump, q)), 6) if len(jump) else ""
                )
    a, b, age = (y[k] for k in ("old", "new", "age"))
    use = y["policy"] == 1
    row["rehome"] = int(use.sum())
    for scale in (1.0, 0.955, 0.94):
        copy = e.copy()
        copy[:, 4] = np.round(copy[:, 4] * scale)
        dynamic, picks, scores = replay(lib, copy, Config())
        np.testing.assert_array_equal(picks, e[:, 2:4])
        residual = (scores - dynamic)[mask]
        if scale == 0.955:
            np.testing.assert_allclose(residual, prior[idx], rtol=0.0, atol=1e-5)
        price = scale * np.minimum(y["recent"], y["p"])
        assert np.all(
            use == ((age >= 60) & (a >= 1e6) & (a > 1.25 * b) & (a - b >= 5e5))
        )
        stamp = str(round(scale * 1000))
        row["negative_" + stamp] = int((residual < -1).sum())
        row["min_" + stamp] = round(float(residual.min()), 2)
        for mult, arm in ((1.25, "p145"), (1.0, "p171")):
            keep = use & ~((a > 1.25 * b + mult * price) & (a - b >= 5e5 + price))
            row[arm + "_kept_" + stamp] = int(keep.sum())
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("names", nargs="+")
    a = ap.parse_args()
    lib = module(a.folder / "base.py")
    w = None
    for n in a.names:
        rec = measure(a.folder, a.data, lib, n)
        if w is None:
            w = csv.DictWriter(sys.stdout, fieldnames=list(rec), lineterminator="\n")
            w.writeheader()
        w.writerow(rec)


if __name__ == "__main__":
    main()
