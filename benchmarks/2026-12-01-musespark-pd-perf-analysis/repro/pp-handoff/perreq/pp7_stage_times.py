"""Align device starts and completions; reconstruct observed terminal chunk.
Use the same stage order as pp_restore_inputs. Local numeric output only.
"""

import sys
import numpy as np
from pathlib import Path
from pp_ratio_budget import ORDER


def load(root, table, n):
    x = np.load(table / (n + ".rows.npz"))["x"]
    q = {k: [] for k in ORDER}
    with (root / (n + ".runs.tsv")).open() as f:
        for line in f:
            if not line.rstrip().endswith("_fwd"):
                continue
            dev, host, start, done, name = line.split()
            if name.startswith(("muse_spark_", "unquant_")):
                q[dev].append([float(host), float(start), float(done)])
    v = np.stack([np.array(sorted(q[k], key=lambda p: p[1])) for k in ORDER], axis=1)
    (i,) = np.flatnonzero(np.abs(v[:, 0, 0] - x[0, 0]) <= 1e-6)
    data = v[i : i + len(x)]
    assert i >= 12 and len(data) == len(x)
    assert np.max(np.abs(data[:, 0, 0] - x[:, 0])) < 1e-6
    assert np.max(np.abs((data[:, :, 2] - data[:, :, 1]) * 1000 - x[:, 10:])) < 0.006
    previous = v[i - 1 : i - 1 + len(x), :, 2]
    assert (data[:, :, 1] >= previous).all() and (
        data[:, 1:, 1] >= data[:, :-1, 2]
    ).all()
    assert (data[:, :, 1] >= data[:, :, 0]).all()
    return np.concatenate((data, previous[:, :, None]), axis=2)


def owner_check(z, table, n):
    x, a = z["x"], z["ages"]
    q = np.load(table / (n + ".rows.npz"))
    ob = q["owners"]
    starts = {}
    ends = {}
    for i, p, w, j in ob:
        if j == 0:
            continue
        starts.setdefault((i, p), []).append((j, w))
        ends.setdefault((i, p + w), []).append(j)
    result = []
    for row, age in zip(x, a):
        first, last = map(int, age[:2])
        out = starts.get((first, int(row[9] + row[10])), [])
        stop = ends.get((last, int(row[7])), [])
        candidates = [j for j, w in out if j in stop]
        result.append(
            (
                len(out),
                len(stop),
                len(candidates),
                int(
                    len(out) > 0 and max(w for _, w in out) >= row[7] - row[9] - row[10]
                ),
            )
        )
    return np.asarray(result)


if __name__ == "__main__":
    root, table, base, out = map(Path, sys.argv[1:5])
    for n in sys.argv[5:]:
        z = np.load(base / (n + ".ext.npz"))
        v = load(root, table, n)
        o = owner_check(z, table, n)
        a = z["ages"]
        ok = a[:, 0] >= 0
        print(
            n,
            len(v),
            ok.sum(),
            (o[:, 2] > 0).sum(),
            (o[:, 2] == 1).sum(),
            (ok & (o[:, 1] == 0)).sum(),
            (ok & (o[:, 0] == 0)).sum(),
            flush=True,
        )
        np.savez(out / (n + ".stages.npz"), v=v, o=o)
