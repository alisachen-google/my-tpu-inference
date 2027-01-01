"""Measured PP work fully contained in a missing SWA interval. Strict joins.

An observed period without enough active decoding is not a causal estimate.
Never sum elapsed times across stages or across overlapping requests.
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from pp_result_wait import weights


def one(matched, staged, raw, clients, n):
    y = np.load(clients / (n + ".clients.npy"))
    m = np.load(matched / (n + ".matched.npy"))
    a = np.load(raw / (n + ".rows.npz"))
    x = a["x"]
    v = np.load(staged / (n + ".stages.npz"))["v"]
    clocks = np.load(staged / "strict" / (n + ".ext.npz"))
    g = [clocks["q0"], clocks["q1"]]
    (cap,) = {int(q[:, 1].max()) for q in g}
    day = int(y[:, 1].min() // 86400) * 86400
    assert np.max(np.abs(x[:, 10:] - (v[:, :, 2] - v[:, :, 1]) * 1e3)) < 0.006
    entries = defaultdict(list)
    owners = defaultdict(list)
    for i, p, w, o in a["owners"]:
        if o > 0:
            entries[i, p, w].append(o)
            owners[o].append((i, p, w))
    tags = np.full(len(x), -1, dtype=np.int8)
    links = gaps = used = solo = 0
    for j, w, t, p, f, *_ in m:
        if f == p:
            continue
        first, last = map(int, y[j, 12:14])
        if y[j, 11] != 1 or len(entries[first, p, w]) != 1:
            continue
        (owner,) = entries[first, p, w]
        series = sorted(owners[owner])
        if (
            series[0] != (first, p, w)
            or series[-1][0] != last
            or sum(q[2] for q in series) != t - p
        ):
            continue
        if any(s[1] + s[2] != u[1] for s, u in zip(series, series[1:])):
            continue
        links += 1
        gaps += f - p
        for i, offset, size in series:
            if offset + size <= f:
                used += size
                if x[i, 1] == 1:
                    assert tags[i] < 0 and x[i, 2] == size
                    tags[i] = int(y[j, 0])
                    solo += size
    assert solo <= used <= gaps
    dt = [t[:, 0] + delta for t in g for delta in (-0.5, 0, 0.5)]
    out = dict(
        name=n,
        cap=cap,
        requests=links,
        gaps=gaps,
        whole=used,
        solo=solo,
        solo_batches=int((tags >= 0).sum()),
    )
    for s in (0, 7):
        pick = tags >= 0
        t = v[pick, s, 1:3] + day
        dest = tags[pick]
        assert np.all(t[:, 1] >= t[:, 0]) and np.all(t[1:, 0] >= t[:-1, 1])
        bounds = np.unique(np.concatenate([t.ravel(), *dt]))
        durations = np.diff(bounds)
        mid = bounds[:-1] + durations / 2
        idx = np.searchsorted(t[:, 0], mid) - 1
        active = (idx >= 0) & (mid < t[idx, 1])
        before, low, valid, both = weights(g, mid, 0.5, cap)
        under = np.stack(both, axis=0)
        lane = under[dest[idx], np.arange(len(mid))]

        def seconds(mask):
            return round(durations[active & mask].sum(), 6)

        out.update(
            {
                f"p{s}_s": seconds(True),
                f"p{s}_sampled": seconds(valid),
                f"p{s}_under": seconds(valid & (lane > 0)),
                f"p{s}_either": seconds(valid & (under.sum(axis=0) > 0)),
                f"p{s}_previous": seconds(
                    before & (np.stack(low, axis=0)[dest[idx], np.arange(len(mid))] > 0)
                ),
            }
        )
        assert abs(seconds(True) - np.diff(t).sum()) < 1.0e-5
    return out


if __name__ == "__main__":
    w = None
    for n in sys.argv[5:]:
        q = one(*map(Path, sys.argv[1:5]), n)
        if w is None:
            w = csv.DictWriter(sys.stdout, list(q), lineterminator="\n")
            w.writeheader()
        w.writerow(q)
