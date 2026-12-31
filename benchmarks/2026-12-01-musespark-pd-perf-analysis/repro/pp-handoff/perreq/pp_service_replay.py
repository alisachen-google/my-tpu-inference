"""Eligibility screen with route order as a proxy for scheduler arrival order.
An observed queue at +h was affected by the original decision. The counts
are directional exposures, not inferred effects of an alternative policy.
"""

from pathlib import Path
import argparse
import numpy as np
from pp_admission_signal import window, opportunities
from pp_signal import by_rank


def assess(x, q, horizon=3, margin=0.05, stages=8, age=4096, cap=4):
    if min(stages, age, cap) <= 0 or horizon < 0:
        raise ValueError("bad dimensions")
    v = x[x[:, 6] > x[:, 3]]
    i = opportunities(x, 60, margin)
    if not len(i):
        return np.zeros(3, int)
    t = i[:, 6]
    sign = 1 - 2 * i[:, 0]

    def rank(r):
        return age * np.searchsorted(np.sort(x[:, 1]), r[:, 1]) - r[:, 7]

    r = rank(v)
    fi = rank(i)
    other = (
        (v[:, 0] != i[:, 0, None])
        & (v[:, 3] < t[:, None])
        & (v[:, 6] > t[:, None] + margin)
    )
    diffs = np.min(np.where(other, r[None, :] - fi[:, None], np.inf), axis=1)
    seen, y = window(q, t + horizon, cap, 0.5)
    n = 2 * stages
    gap = by_rank(x, 3, t, n) - by_rank(x, 4, t, n)
    full = (np.searchsorted(np.sort(x[:, 3]), t) >= n) & (
        np.searchsorted(np.sort(x[:, 4]), t) >= n
    )
    alt = full & (diffs >= 0) & (diffs <= 2 * n * age) & (gap * sign < 0) & seen
    return np.array(
        [alt.sum(), (alt & (y * sign < 0)).sum(), (alt & (y * sign > 0)).sum()]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="+")
    a = p.parse_args()
    for sec in (1, 3, 5):
        out = []
        for path in a.paths:
            with np.load(path) as z:
                out.append(assess(z["x"], [z["q0"], z["q1"]], sec))
        a1 = np.asarray(out)
        print(sec, *a1.sum(axis=0), (a1[:, 1] - a1[:, 2]).tolist())
