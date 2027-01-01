"""Compare per-request prefix lengths with PP0 long-recompute records.
Match unambiguous owner edges using actual lengths, never estimated lengths.
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def check(saved, admit, steps, clients, offers, name):
    actual = np.load(admit / (name + ".diag.npy"))
    y = np.load(clients / (name + ".clients.npy"))
    o = np.load(offers / (name + ".offers.npy"))
    v = np.load(steps / (name + ".rows.npz"))
    owner = set((int(i), int(p), int(w)) for i, p, w, j in v["owners"] if j > 0)
    ix = defaultdict(list)
    for j, row in enumerate(y):
        if o[j, 2]:
            assert row[11] == 1 and row[12] == o[j, 5]
            ix[int(o[j, 5]), int(row[5]), int(o[j, 3] + o[j, 4]) * 256].append(j)
    records = defaultdict(list)
    for i, w, t, f, h, loaded, p, need in actual:
        assert t == p + need and (i, p, w) in owner
        if need < 4096:
            continue
        if (i, t, p) in ix:
            records[i, t, p].append((w, f, h, loaded))
    linked = []
    for (i, t, p), q in records.items():
        ids = ix[i, t, p]
        if len(ids) != 1 or len(q) != 1:
            continue
        j = ids[0]
        w, f, h, loaded = q[0]
        if f < p:
            continue
        linked.append(
            (j, w, t, p, f, h, loaded, int(o[j, 1]), int(o[j, 3]), int(o[j, 4]))
        )
    m = np.asarray(linked, np.int64)
    assert len(set(m[:, 0])) == len(m)
    j, w, t, p, f, h, loaded, k, dev, host = m.T
    assert np.all(f % 256 == 0) and np.all(p % 256 == 0)
    if "--private" in sys.argv:
        np.save(name + ".matched.npy", m, allow_pickle=False)
    gap = f - p
    n = name.removesuffix("-1")[-2:]
    a = np.load(saved / f"control{n}-ready,16,30,native,0.npy")[j]
    b = np.load(saved / f"revised{n}-ready,48,30,native,0.npy")[j]
    assert np.all((a[:, 5] + a[:, 6]) * 256 == p)
    predicted = (a[:, 11] - a[:, 2]) * 256
    estimated = (b[:, 11] - b[:, 2]) * 256
    return dict(
        name=name,
        record=len(actual),
        linked=len(m),
        gap_n=int((gap > 0).sum()),
        gap=int(gap.sum()),
        fresh=int((t - p).sum()),
        fromzero=int(gap[p == 0].sum()),
        hitok=int((a[:, 2] * 256 == p).sum()),
        fullok=int((a[:, 11] * 256 == f).sum()),
        agree=int(((gap > 0) & (predicted > 0)).sum()),
        covered=int(np.minimum(gap, predicted).sum()),
        predicted=int(predicted.sum()),
        pred_n=int((predicted > 0).sum()),
        updated=int(estimated.sum()),
        changed_hit=int(((b[:, 2] - a[:, 2]) * 256).sum()),
        offer=int(gap[k > 0].sum()),
        offered=int(((gap > 0) & (k > 0)).sum()),
        loaded=int(gap[loaded > 0].sum()),
        barrier=int(gap[(k == 0) & (loaded == 0)].sum()),
        sub_window=int(gap[gap <= 2048].sum()),
        ge_32k=int(gap[gap >= 32768].sum()),
        ge_32kn=int((gap >= 32768).sum()),
    )


if __name__ == "__main__":
    import csv

    w = None
    for name in [n for n in sys.argv[6:] if n != "--private"]:
        q = check(*map(Path, sys.argv[1:6]), name)
        if w is None:
            w = csv.DictWriter(sys.stdout, list(q), lineterminator="\n")
            w.writeheader()
        w.writerow(q)
