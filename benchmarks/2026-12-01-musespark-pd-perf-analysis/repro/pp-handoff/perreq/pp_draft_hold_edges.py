"""Describe host-visible draft time relative to TP0 receive reservations.

Each timestamp comes from a single UTC day. Anchor at the latest draft start
across ranks, never the end of the step. The 'asof' cohort uses only prior
events, including whether a second slot was already taken. The 'solo' cohort
also requires that the reservation ultimately closes without any simultaneous
lease. That conditioning uses the future and is only a diagnostic. Neither
cohort shows causation. Exports only aggregates, grouped by time since start.
"""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from pp_draft_submission import normalized, join
from pp_draft_neighbors import eligible


def ages(U, stamp, midnight):
    """Return us since the latest idle→busy transition for active single leases."""
    at = U[:, 0] - midnight * 10**6
    held = U[:, 1]
    if (
        np.any(np.diff(at) < 0)
        or np.any(held < 0)
        or np.any(np.abs(np.diff(held, prepend=0)) > 1)
    ):
        raise ValueError("Expected a complete sequence of slot transitions")
    prev = np.r_[0, held[:-1]]
    starts = np.flatnonzero((prev == 0) & (held == 1))
    ends = np.flatnonzero((prev == 1) & (held == 0))
    if len(starts) == len(ends) + 1:
        # Open interval: include its past but never count it as completed.
        ends = np.append(ends, len(held))
    if (
        not len(starts)
        or len(starts) != len(ends)
        or np.any(starts >= ends)
        or np.any(ends[:-1] >= starts[1:])
    ):
        raise ValueError("Malformed receive epochs")
    # Find the first instant with two concurrent slots. Such an epoch never
    # re-enters the single cohort until the entire pool is empty again.
    change = np.r_[np.flatnonzero(held != 1), len(held)]
    limit = change[np.searchsorted(change, starts)]
    begin = at[starts]
    stop = np.r_[at, np.iinfo(np.int64).max][limit]
    idx = np.searchsorted(begin, stamp, side="right") - 1
    asof = (idx >= 0) & (stamp < stop[idx])
    solo = (limit == ends) & (ends < len(held))
    age = np.where(asof, stamp - begin[idx], -1)
    return age, asof & solo[idx]


def observations(args, name, leg):
    stub = name + "." + leg
    U, X, Q = (
        np.load(args.cache / (stub + "." + key + ".npy"))
        for key in ("stage", "cycle86", "queue87")
    )
    ok, _ = eligible(X, Q, args.start, args.stop, args.cap, 1)
    cube, _, fd, _, _, ft, _, valid = normalized(str(args.ranks / stub))
    _, left, right, common, pending, _ = join(X[ok], cube, fd, ft, valid)
    age, solo = ages(U, left, args.midnight)
    return np.c_[
        age, solo, right - left, common, pending, X[ok, 1] * 1000, X[ok, 4] * 1000
    ]


def summary(x):
    slow = x[:, 2] > 4000
    return [
        len(x),
        int(slow.sum()),
        round(100 * slow.mean(), 3),
        *np.round(x[:, 2:].mean(axis=0), 2).tolist(),
        round(np.maximum(0, x[:, 2] - 4000).sum() / 1e6, 5),
    ]


def main(args):
    if not 0 <= args.start < args.stop <= 86400 or args.midnight % 86400:
        raise ValueError("Expected UTC midnight in seconds and a within-day interval")
    print(
        "age_ms n over_4ms pct mean_draft_us simultaneous_us submit_overlap_us cycle_us target_us excess_seconds"
    )
    bounds = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 40, 50, 100, 2000]
    for name in args.names:
        x = np.vstack([observations(args, name, k) for k in ("decode", "decode2")])
        for mode, mask in [("asof", x[:, 0] >= 0), ("solo", x[:, 1] > 0)]:
            if not mask.any():
                continue
            print(name, mode, *summary(x[mask]))
            for lo, hi in zip(bounds, bounds[1:]):
                sel = mask & (x[:, 0] >= lo * 1000) & (x[:, 0] < hi * 1000)
                if sel.any():
                    print(lo, *summary(x[sel]))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("ranks", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--stop", type=float, required=True)
    p.add_argument("--cap", type=int, default=4)
    p.add_argument("--midnight", type=int, required=True)
    main(p.parse_args())
