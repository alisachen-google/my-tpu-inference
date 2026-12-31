"""Align draft tails, PJRT submissions and optional PP staging observations.

One UTC day. Inputs are the rank29, pjrt29, tgt29, cycle86 and queue87
extracts. For a staging trace supply --logs pointing to the stall directory.
Queue state and staging are sampled at target START, before the outcome.
Durations are host-visible, including synchronization and progress delays.
They don't measure compute utilization, transfers or the causal delay of a
late submission. Results are anonymous.
"""

import argparse
import gzip
from pathlib import Path
import numpy as np

from pjrt_submission29 import normalized
from pp_draft_neighbors import eligible
from pp_staging import Timeline


def join(cycles, cube, draft_finished, target_finished, valid):
    """Find exact adjacent target starts and return the next draft span.

    Times and durations are in integer microseconds, per-rank submissions
    were matched to completion by pjrt_submission29.
    """
    starts = cube[:, :, 2].max(1)
    ok = np.flatnonzero(starts > 0)
    if not np.all(np.diff(starts[ok]) > 0):
        raise ValueError("nonmonotone target starts")
    ts = np.rint(cycles[:, 0] * 1e6).astype(np.int64)
    pos = np.searchsorted(starts[ok], ts)
    if np.any(pos >= len(ok)):
        raise ValueError("cycle outside trace")
    i = ok[pos]
    j = i + 1
    if np.any(j >= len(starts)) or not (valid[i] & valid[j]).all():
        raise ValueError("incomplete cycle")
    np.testing.assert_array_equal(starts[i], ts)
    np.testing.assert_array_equal(starts[j] - ts, np.rint(cycles[:, 1] * 1000))
    left = cube[j, :, 0].max(1)
    right = cube[j, :, 1].max(1)
    np.testing.assert_array_equal(right - left, np.rint(cycles[:, 5] * 1000))
    if np.any((left < ts) | (right > starts[j]) | (right <= left)):
        raise ValueError("draft outside cycle")
    common = np.maximum(0, cube[j, :, 1].min(1) - left)
    last = draft_finished[j].max(1)
    pending = np.clip(last - left, 0, right - left)
    target_ahead = target_finished[j].max(1) < left
    return ts, left, right, common, pending, target_ahead


def hit_count(a, b, c, d, shift_us):
    """How many [a,b) intervals intersect any [c,d) event after shifting A."""
    if not (np.all(a < b) and np.all(c < d)):
        raise ValueError("invalid event")
    starts = np.searchsorted(np.sort(c), b + shift_us, "left")
    ended = np.searchsorted(np.sort(d), a + shift_us, "right")
    return int((starts > ended).sum())


def state_at(timeline, midnight, ts):
    """Staging state immediately BEFORE each target start, plus last release age."""
    if not timeline.states or midnight % 86400:
        raise ValueError("missing staging data or invalid origin")
    t, used, waits = np.asarray(timeline.states, dtype=np.int64).T
    t = t - int(midnight) * 1000000
    if not t[0] < ts.min() or not 0 <= ts.min() <= ts.max() < 86400 * 1000000:
        raise ValueError("check transfer time origin")
    if ts.max() > t[-1] and (used[-1] or waits[-1]):
        raise ValueError("incomplete transfer capture")
    index = np.searchsorted(t, ts, "left") - 1
    released = t[np.diff(used, prepend=0) < 0]
    age = ts - np.r_[-(10**12), released][np.searchsorted(released, ts, "left")]
    return used[index], waits[index], age


def row(title, data, selected, limit):
    ts, left, right, common, pending, early = data
    duration = right - left
    n = int(selected.sum())
    if not n:
        return
    tail = selected & (duration > limit)
    count = int(tail.sum())
    out = [
        title,
        n,
        count,
        round(100 * count / n, 4),
        round(duration[selected].mean(), 2),
    ]
    if count:
        out += [
            int(np.median(duration[tail])),
            int((common[tail] > limit).sum()),
            int(np.median(common[tail])),
            round(pending[tail].mean(), 2),
            int((pending[tail] > 0).sum()),
            int(early[tail].sum()),
            round(np.maximum(duration[tail] - limit, 0).sum() / 1e6, 4),
        ]
    print(*out)


def report(name, args):
    print(
        "group total slow pct avg_us slow_median_us shared_slow shared_median_us submit_overlap_avg_us submit_late target_ready excess_sec"
    )
    per_worker = []
    limit = args.threshold * 1000
    for rank in range(args.workers):
        stub = name + ".decode" + (str(rank + 1) if rank else "")
        x, q = [
            np.load(args.cycles / (stub + suffix), mmap_mode="r")
            for suffix in (".cycle86.npy", ".queue87.npy")
        ]
        keep, group = eligible(x, q, args.start, args.stop, args.cap, args.max_age)
        if not keep.any():
            raise ValueError("empty sample")
        cube, _, fd, _, _, ft, _, valid = normalized(str(args.ranks / stub))
        data = join(x[keep], cube, fd, ft, valid)
        ts, left, right = data[:3]
        row(stub, data, np.ones(len(ts), bool), limit)
        row("busy", data, group[keep] == 3, limit)
        row("no_transfer", data, group[keep] == 0, limit)
        if args.logs:
            with gzip.open(args.logs / (stub + ".gz"), "rt", errors="replace") as f:
                staging = Timeline.read(f)
            used, waits, age = state_at(staging, args.midnight, ts)
            for k in range(staging.slots + 1):
                row(f"held_{k}", data, used == k, limit)
            row("waiting", data, waits > 0, limit)
            row("released_last20ms", data, (used == 0) & (age <= 20000), limit)
            row("idle_20ms", data, (used == 0) & (age > 20000), limit)
            row("busy_held", data, (used > 0) & (group[keep] == 3), limit)
            row(
                "busy_idle20",
                data,
                (used == 0) & (age > 20000) & (group[keep] == 3),
                limit,
            )
        slow = (right - left) > limit
        per_worker.append((left[slow], right[slow]))
    for i, (a, b) in enumerate(per_worker):
        for j, (c, d) in enumerate(per_worker):
            if i >= j:
                continue
            # A fixed inner sample for every shift prevents boundary bias.
            k = (a >= (args.start + 5) * 1e6) & (b <= (args.stop - 5) * 1e6)
            print(
                name,
                i,
                j,
                "inner",
                int(k.sum()),
                "overlap by offset ms",
                {
                    ms: hit_count(a[k], b[k], c, d, ms * 1000)
                    for ms in (-5000, -1000, -100, -10, 0, 10, 100, 1000, 5000)
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ranks", type=Path)
    p.add_argument("cycles", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--stop", type=float, required=True)
    p.add_argument("--cap", type=int, default=4)
    p.add_argument("--max-age", type=float, default=1)
    p.add_argument("--threshold", type=float, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--logs", type=Path)
    p.add_argument("--midnight", type=int)
    a = p.parse_args()
    if a.logs and a.midnight is None:
        p.error("--midnight (UTC Unix seconds) required with --logs")
    if (
        not 0 <= a.start < a.stop <= 86400
        or min(a.threshold, a.cap, a.workers, a.max_age) <= 0
    ):
        p.error("invalid analysis interval or limits")
    for name in a.names:
        report(name, a)
