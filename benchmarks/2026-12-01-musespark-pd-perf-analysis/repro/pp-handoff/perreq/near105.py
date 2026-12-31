"""Use the instant of TP0's store_offer as a marker, not the DMA time.

Identify the gap in PJRT submissions containing the log marker. Compare
the elapsed time from last target submission, target execution end and
next draft submission. Exclude long idle cycles and missing samples.
"""

import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
from pjrt_submission29 import normalized


def stream(stub):
    cycles = np.load(stub + ".cycle86.npy")
    with contextlib.redirect_stdout(io.StringIO()):
        tr, d, fd, _, t, ft, _, ok = normalized(stub)
    i = np.flatnonzero(ok[:-1] & ok[1:])
    j = i + 1
    a = tr[i, :, 2].max(1)
    b = tr[i, :, 3].max(1)
    c = tr[j, :, 0].max(1)
    e = tr[j, :, 1].max(1)
    g = tr[j, :, 2].max(1)
    assert np.array_equal(a / 1e6, cycles[:, 0])
    assert np.array_equal((g - a) / 1e3, cycles[:, 1])
    starts = t[i].max(1)
    assert (np.diff(starts) > 0).all()
    return cycles, starts, ft[i].max(1), b, d[j].max(1), c, e, g, t[j].max(1)


def collect(rows, markers, folder, name, shift=0):
    result = []
    for role in [0, 1]:
        stub = str(folder / (name + "." + ["decode", "decode2"][role]))
        cyc, start, ret, end, dstart, ddev, dend, tnext, nextsubmit = stream(stub)
        ix = np.flatnonzero((rows[:, 3] == role) & np.isfinite(markers[:, 0]))
        stamp = (markers[ix, 0] + shift / 1e3) * 1e6
        idx = np.searchsorted(start, stamp, side="right") - 1
        keep = (idx >= 0) & (stamp <= nextsubmit[idx])
        idx = idx[keep]
        stamp = stamp[keep]
        ix = ix[keep]
        shared = np.bincount(idx, minlength=len(start))[idx]
        ages = (stamp - ret[idx]) / 1e3
        lag = (dstart[idx] - stamp) / 1e3
        gap = (ddev[idx] - end[idx]) / 1e3
        cover = (end[idx] - ret[idx]) / 1e3
        host = (dstart[idx] - ret[idx]) / 1e3
        second = (tnext[idx] - dend[idx]) / 1e3
        result.append(
            np.column_stack(
                (
                    ix,
                    role + np.zeros(len(ix)),
                    idx,
                    shared,
                    ages,
                    lag,
                    gap,
                    cover,
                    host,
                    second,
                    cyc[idx, 1:],
                    markers[ix, 0],
                    rows[ix, 5] - rows[ix, 9],
                    rows[ix, 5],
                    rows[ix, 8],
                    markers[ix, 1],
                )
            )
        )
    return np.concatenate(result)


def summary(a):
    (
        ix,
        rank,
        cycle,
        num,
        age,
        lag,
        gap,
        cover,
        host,
        second,
        ms,
        r,
        s,
        main,
        draft,
        stamp,
        delta,
        p,
        uncached,
        offered,
    ) = a.T
    q = (ms <= 150) & (r == s) & (num == 1)
    print(
        "joined,single,unchanged,prior to next draft",
        len(a),
        int((num == 1).sum()),
        q.sum(),
        int((q & (lag >= 0)).sum()),
    )
    for lo, hi in zip(
        (0, 4096, 65536, 131072, 262144, 524288),
        (4096, 65536, 131072, 262144, 524288, 2**32),
    ):
        sel = q & (delta >= lo) & (delta < hi)
        if not sel.any():
            continue
        print(
            lo,
            sel.sum(),
            "age,lag,first,cover,host,second,total,target,draft",
            *(
                np.median(k[sel]).round(3)
                for k in (age, lag, gap, cover, host, second, ms, main, draft)
            ),
            "P90/mean first",
            np.percentile(gap[sel], 90).round(2),
            gap[sel].mean().round(2),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cycles", "clock", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--shift", type=float, default=0)
    p.add_argument("--save", action="store_true")
    z = p.parse_args()
    for name in z.names:
        rows = np.load(z.clock / (name + ".69.npz"))["rows"]
        data = np.load(z.folder / (name + ".offers105.npy"))
        a = collect(rows, data, z.cycles, name, z.shift)
        if z.save:
            np.save(z.folder / (name + ".near105.npy"), a)
        print(name, flush=True)
        summary(a)
