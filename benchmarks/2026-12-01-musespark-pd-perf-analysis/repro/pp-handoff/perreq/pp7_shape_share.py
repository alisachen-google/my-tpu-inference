"""Bucket the last observed program by new tokens and continuation.
No input IDs in aggregates. Detail arrays must remain in scratch space.
"""

from collections import defaultdict
import sys
import csv
from pathlib import Path
import numpy as np
from pp7_stage_work import replay


def shape(q, x, a):
    b = q["x"]
    owners = defaultdict(dict)
    for i, p, w, j in q["owners"]:
        if j:
            assert j not in owners[i]
            owners[i][j] = (p, w)
    last = a[:, 1].astype(int)
    new = x[:, 7] - x[:, 9] - x[:, 10]
    cont = np.zeros(len(last), int)
    before = np.zeros(len(last), int)
    wb = np.zeros(len(last), int)
    for r, i in enumerate(last):
        if i < 0:
            continue
        keep = [
            (p, w)
            for j, (p, w) in owners.get(i, {}).items()
            if j in owners.get(i + 1, {})
        ]
        if keep:
            cont[r] = sum(w for p, w in keep)
            wb[r] = max(w for p, w in keep)
        before[r] = sum(
            w
            for j, (p, w) in owners.get(i, {}).items()
            if j in owners.get(i + 1, {}) and j in owners.get(i - 1, {})
        )
    solo = b[last, 1] == 1
    padded = b[last, 9]
    prev = b[last - 1, 9]
    detail = dict(
        single=(a[:, 0] == last),
        short=(new < 4096),
        row_le_1024=(new <= 1024),
        solo=solo,
        share_cont=cont > 0,
        middle=before > 0,
        shared_large=wb >= 4096,
        lower=padded <= 2048,
        smallest=padded == 1024,
        high=padded > 4096,
        top=padded == 8192,
        slow_prev=prev > 4096,
        after_heavy=b[last - 1, 10:18].mean(axis=1) >= 100,
        large_prefix=x[:, 7] > 131072,
    )
    return detail


def simulate(n, table, base, tracks, device, out=None):
    z = dict(np.load(base / (n + ".ext.npz")))
    r = dict(np.load(tracks / (n + ".stages.npz")))
    q = dict(np.load(table / (n + ".rows.npz")))
    x, a = z["x"], z["ages"]
    info = shape(q, x, a)
    single, short, solo = info["single"], info["short"], info["solo"]
    focus = single & short
    types = dict(
        all=single | ~single, one_short=focus, many_short=(~single) & short, long=~short
    )
    for name, flag in info.items():
        types["short_" + name] = short & flag
        types["one_short_" + name] = focus & flag
    for name, mask in (
        ("solo", solo),
        ("cont", info["share_cont"]),
        ("finish", ~solo & ~info["share_cont"]),
    ):
        for band, f in (
            ("small", info["lower"]),
            ("med", ~info["lower"] & ~info["high"]),
            ("big", info["high"]),
        ):
            types["_".join(("one", name, band))] = focus & mask & f
    cycles = [
        np.load(device / (n + "." + label + ".cycle86.npy"))
        for label in ("decode", "decode2")
    ]
    kept = {}

    def take(n, mode, rank, pick, duration):
        if mode not in ("both", "edge", "bracket"):
            return
        d = kept.setdefault(mode, {})
        for key in ("earlier", "busy", "issue", "gap", "compute"):
            data = sum(v for k, v in duration.items() if k.startswith(key))
            d.setdefault(key, np.zeros(len(a)))[pick] = data
        d.setdefault("n", np.zeros(len(a), bool))[pick] = True

    list(replay(n, z, r["v"], cycles, r["o"][:, 2] == 1, detail=take))
    for mode, d in kept.items():
        valid = d.pop("n")
        total = sum(d.values())
        if out is not None:
            np.savez(
                out / (n + "." + mode + ".mass.npz"), **d, total=total, valid=valid
            )
        for name, mask in types.items():
            m = valid & mask
            rec = dict(
                run=n,
                mode=mode,
                group=name,
                n=int(m.sum()),
                exposed=int((m & (total > 1.0e-6)).sum()),
                batches=int(len(set(a[m, 1]))),
                total=round(float(total[m].sum()), 6),
            )
            yield {**rec, **{k: round(float(v[m].sum()), 6) for k, v in d.items()}}


if __name__ == "__main__":
    roots = list(map(Path, sys.argv[1:6]))
    w = None
    for n in sys.argv[6:]:
        for row in simulate(n, *roots):
            if w is None:
                w = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                w.writeheader()
            w.writerow(row)
