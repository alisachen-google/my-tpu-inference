"""Trace shape for full decode cycles in the common profile interval.
Use with the paired cycle86 and rank29 extracts. Times are UTC seconds.
"""

from pathlib import Path
import argparse
import numpy as np


def view(x, cube):
    starts = cube[:, :, 2].max(1)
    valid = starts > 0
    index = np.flatnonzero(valid)
    i = index[np.searchsorted(starts[valid], np.rint(x[:, 0] * 1e6))]
    j = i + 1
    np.testing.assert_allclose(starts[i] * 1e-6, x[:, 0], rtol=0, atol=2e-6)
    before = cube[i, :, 3]
    begin = cube[j, :, 0]
    end = cube[j, :, 1]
    middle = cube[i, :, 4]
    verify = cube[i, :, 5]
    assert (middle > 0).all() and (verify >= middle).all()
    lo = end.min(1)
    hi = begin.max(1)
    np.testing.assert_allclose(end.max(1) - hi, x[:, 5] * 1000, rtol=0, atol=0.001)
    return (
        np.column_stack(
            [
                np.ptp(begin, axis=1),
                np.ptp(end, axis=1),
                lo - hi,
                np.min(end - begin, 1),
                hi - before.max(1),
                hi - verify.max(1),
                verify.max(1) - middle.max(1),
                middle.max(1) - before.max(1),
                starts[j] - end.max(1),
            ]
        )
        / 1000
    )


def sample(name, args):
    print(name, flush=True)
    for worker in range(2):
        role = ".decode" + ("2" if worker else "")
        stem = name + role
        c = np.load(args.ranks / (stem + ".rank29.npy"), mmap_mode="r")
        z = np.load(args.cycles / (stem + ".cycle86.npy"), mmap_mode="r")
        valid = (
            (z[:, 0] >= args.start)
            & (z[:, 0] + z[:, 1] / 1000 <= args.stop)
            & (z[:, 2] == args.cap)
            & (z[:, 3] == args.cap)
            & (z[:, 1] < 100)
        )
        x = z[valid]
        good = np.flatnonzero(valid)
        times = view(x, c)
        tail = x[:, 5] > 4
        for tag, w in (("short", ~tail), ("tail", tail)):
            if not w.any():
                continue
            print(
                worker,
                tag,
                int(w.sum()),
                "med",
                np.round(np.median(times[w], axis=0), 3).tolist(),
                "p90",
                np.round(np.quantile(times[w], 0.9, axis=0), 3).tolist(),
            )
            print(
                "ms",
                [round(float(x[w, k].mean()), 4) for k in [1, 4, 5]],
                "common>4",
                int((times[w, 2] > 4).sum()),
                "skew>4",
                int((times[w, 0] > 4).sum()),
            )
        for r, mask in [("all", tail), ("common", tail & (times[:, 2] > 4))]:
            print(
                r,
                [
                    (
                        lag,
                        int(
                            np.sum(
                                (good[lag:] - good[:-lag] == lag)
                                & mask[lag:]
                                & mask[:-lag]
                            )
                        ),
                    )
                    for lag in (1, 2, 3, 4, 5, 6, 8, 16, 32)
                ],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ranks", type=Path)
    p.add_argument("cycles", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--cap", required=True, type=int)
    p.add_argument("--start", required=True, type=float)
    p.add_argument("--stop", required=True, type=float)
    a = p.parse_args()
    for name in a.names:
        sample(name, a)
