"""Estimate row and context cost from the difference between two D workers.

Run in the archive directory with a private TMPDIR and one or more 1P2D names.
The first pass builds per-second caches. Keep one directory per log revision.
Fit first and second halves separately with an intercept. Score the second
half by direction of the slower worker. Counts and context are contemporary
with throughput. They do not measure a scheduler intervention.
"""

from decoder_balance import series
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os, sys, json, statistics as st

temp = Path(os.environ.get("TMPDIR", "/tmp"))


def samples(name, role):
    if Path(name).name != name:
        raise ValueError("use a local run name")
    dst = temp / (name + "." + role + ".dcost29.json")
    if not dst.exists():
        rows = series(name, role, True)
        with dst.open("x") as f:
            json.dump(rows, f)
        return rows
    return {int(k): v for k, v in json.loads(dst.read_text()).items()}


def price(v):
    x, y, z = zip(*v)

    def cov(a, b):
        s = st.fmean(a)
        t = st.fmean(b)
        return sum((i - s) * (j - t) for i, j in zip(a, b))

    xx = cov(x, x)
    yy = cov(y, y)
    xy = cov(x, y)
    xz = cov(x, z)
    yz = cov(y, z)
    det = xx * yy - xy * xy
    if det <= 1e-10:
        return None
    row = (xz * yy - yz * xy) / det
    mt = (yz * xx - xz * xy) / det
    if abs(mt) < 1e-10:
        return None
    return [round(row, 3), round(mt, 3), round(row / mt * 1e3)]


def active(r):
    return r[1] * max(0, 1 - r[3] / r[2]) if r[2] > 0 else 0.0


def score(vals, w):
    return round(
        st.fmean(
            ((v[0] * w / 1e6 + v[1]) * v[2] > 0) + 0.5 * ((v[0] * w / 1e6 + v[1]) == 0)
            for v in vals
        )
        * 100,
        2,
    )


if __name__ == "__main__":
    jobs = sys.argv[1:]
    with ProcessPoolExecutor(4) as pool:
        work = {
            n: [pool.submit(samples, n, r) for r in ("decode", "decode2")] for n in jobs
        }
        for n in jobs:
            x, y = [p.result() for p in work[n]]
            common = sorted(x.keys() & y.keys())
            if not common:
                continue
            print(
                n,
                len(common),
                "rows ms,1M token ms,K weight,held-out sign accuracy % rows,0,16,64,128,256,512K,fitted",
            )
            for tag, fn in [("used", lambda r: r[1]), ("active", active)]:
                z = [
                    (
                        x[t][0] - y[t][0],
                        (fn(x[t]) - fn(y[t])) / 1e6,
                        x[t][-1] - y[t][-1],
                    )
                    for t in common
                    if min(x[t][0], y[t][0]) >= 2 and max(x[t][-1], y[t][-1]) < 30
                ]
                mid = len(z) // 2
                a, b = z[:mid], z[mid:]
                if mid < 3:
                    continue
                f = price(a)
                g = price(b)
                if f is None or g is None:
                    continue
                print(
                    tag,
                    len(z),
                    f,
                    g,
                    *[
                        score(b, w)
                        for w in [
                            1e15,
                            0,
                            16384,
                            65536,
                            131072,
                            262144,
                            524288,
                            f[-1] * 1e3,
                        ]
                    ],
                    flush=True,
                )
