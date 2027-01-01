"""Within-cell comparisons of PP0 time, never raw DMA latency.

Require one-to-one matches by the end timestamp, restrict to one request
per batch, compare transferred prefixes with device hits of similar shape.
Coefficient uncertainty groups each run's launches into minute blocks.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def join(run, folder):
    d = pd.read_csv(folder / (run + ".csv")).sort_values("finish")
    e = pd.read_csv(folder / (run + ".events"))
    assert e.track.nunique() == 1
    e["end"] = e["at"] + e.ms * 1e-3
    t = pd.merge_asof(
        d, e.sort_values("end"), left_on="finish", right_on="end", direction="nearest"
    )
    t["abs_us"] = (t.finish - t.end).abs() * 1e6
    assert t.end.nunique() == len(d) and t.abs_us.max() < 2.1, (
        run,
        t.end.nunique(),
        len(d),
        t.abs_us.max(),
    )
    t["run"] = run
    t["busy"] = t.ms
    t["wall"] = t.gap + t.ms
    t["kv"] = t.host + t.hbm
    t["hit"] = 1.0 * (t.host > 0)
    t["units"] = t.host / 65536.0
    t["kvunits"] = t.kv / 65536.0
    t["newunits"] = t.new / 1024.0
    t["cross"] = t.kvunits * t.newunits
    t["tail"] = t.p0 - t.ms
    t["sched"] = t.queue > 0
    t["queued0"] = t.queued > 0
    t["minute"] = t.run + "_" + t.group.astype(str)
    return t


def fit(x, scale=32768, piece=512, q=True, feed=False, full=False):
    t = x[(x.seq == 1) & (x.kv > 0)].copy()
    if full:
        t = t[(t.host == 0) | (t.hbm == 0)].copy()
    t["size"] = t.kv // scale
    t["piece"] = (t.new - 1) // piece
    keys = ["run", "pad", "size", "piece"]
    if q:
        keys.append("sched")
    if feed:
        keys.append("queued0")
    support = t.groupby(keys)["hit"].transform("nunique") == 2
    t = t[support].copy()
    X = ["hit", "units", "newunits", "kvunits", "cross"]
    Y = ["busy", "gap", "wall", "tail"]
    a = t[X + Y] - t.groupby(keys)[X + Y].transform("mean")
    x = a[X].to_numpy()
    y = a[Y].to_numpy()
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    assert rank == len(X)
    errors = y - x @ beta
    r = dict(
        cell_k=scale,
        piece=piece,
        queue=int(q),
        pushed=int(feed),
        allhost=int(full),
        rows=len(t),
        positive=int(t.hit.sum()),
        groups=t.groupby(keys).ngroups,
    )
    basis = np.linalg.pinv(x.T @ x)
    groups = np.unique(t.minute, return_inverse=True)[1]
    for k, yname in enumerate(Y):
        scores = np.zeros((groups.max() + 1, len(X)))
        np.add.at(scores, groups, x * errors[:, k, None])
        cov = basis @ scores.T @ scores @ basis
        for term, params in (
            ("setup", [1, 0]),
            ("k64", [0, 1]),
            ("k128", [1, 2]),
            ("k256", [1, 4]),
        ):
            vec = np.array(params + [0] * (len(X) - 2))
            coeff = vec @ beta[:, k]
            se = np.sqrt(max(0, vec @ cov @ vec))
            r[f"{yname}_{term}"] = round(coeff, 4)
            r[f"{yname}_{term}_err"] = round(se, 4)
    return r


def main(args):
    folder = Path(args[1])
    allrows = []
    for name in args[2:]:
        t = join(name, folder)
        print(
            name,
            len(t),
            int(t.host.sum()),
            round(t.ms.sum() / 1e3, 3),
            round(t.abs_us.max(), 3),
            round(t["tail"].sum() / 1e3, 3),
            file=sys.stderr,
        )
        allrows.append(t)
    data = pd.concat(allrows, ignore_index=True)
    rows = []
    for arm in args[2:] + ["all"]:
        d = data if arm == "all" else data[data.run == arm]
        for setting in (
            (32768, 512, True, False, False),
            (16384, 256, True, False, False),
            (65536, 1024, True, False, False),
            (32768, 512, False, False, False),
            (32768, 512, True, True, False),
            (32768, 512, True, False, True),
        ):
            rows.append(dict(run=arm, **fit(d, *setting)))
    pd.DataFrame(rows).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main(sys.argv)
