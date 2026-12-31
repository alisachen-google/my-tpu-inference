"""Estimate overlap at the first PP fence in each reported window.

Input CRI timestamps reflect log reception. Reconstruct only the first wait,
whose duration is exact within rounding when the window reports one sync.
Otherwise derive a range from count, sum, maximum, without imputing remaining
wait locations. Never add concurrent stages as wall time.
"""

import argparse
import gzip
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from fence105 import RX
from pp_dispatch30 import stages as stage_log
from pp_dispatch30 import summary, trace

BEGIN = re.compile(
    r"\[(?:[0-9-]+) (\d+):(\d+):(\d+) PP(\d+) [^\]]+\] KV free fence: device sync over (\d+) in-flight"
)
TAIL = re.compile(
    rb"I\d{4} (\d+):(\d+):([\d.]+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)ExecutablesComplete\(([^)]*)\)"
)


def cri(path):
    """Read an uncompressed CRI extract or one set of archived prefill shards."""
    if path.is_file():
        with path.open("rb") as stream:
            yield from stream
        return
    files = [
        f
        for f in sorted(path.rglob("sglang-server.0.*.gz"))
        if f.parent.parent.name.endswith("-prefill-0")
    ]
    assert len({f.parent for f in files}) == 1
    for f in files:
        with gzip.open(f, "rb") as stream:
            yield from stream


def window(path, lo, hi):
    first = {}
    bins = []
    delay = []
    for raw in cri(path):
        if b"KV free fence" not in raw:
            if (
                b"ExecutablesComplete(" in raw
                and b"fwd" in raw
                and b"dflash" not in raw
            ):
                m = TAIL.search(raw)
                if m:
                    clock = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])
                    if lo <= clock < hi:
                        lag = (
                            datetime.fromisoformat(
                                raw.split(b" ", 1)[0].decode().replace("Z", "+00:00")
                            ).timestamp()
                            % 86400
                            - clock
                        )
                        delay.append(lag)
            continue
        line = raw.decode(errors="replace")
        b = BEGIN.search(line)
        if b:
            t = (
                datetime.fromisoformat(
                    line.split(" ", 1)[0].replace("Z", "+00:00")
                ).timestamp()
                % 86400
            )
            rank = int(b[4])
            assert rank not in first
            first[rank] = (t, int(b[5]))
            continue
        m = RX.search(line)
        if not m:
            continue
        h, minute, s = map(int, m.group(1, 2, 3))
        end = h * 3600 + minute * 60 + s
        rank, period, n, num = map(int, m.group(5, 6, 7, 8))
        t, pending = first.pop(rank, (-1, 0))
        if period != 60 or end - period - 1 < lo or end + 1 > hi:
            continue
        assert (num > 0) == (t >= 0) and (t < 0 or end - period - 1 <= t < end + 1)
        ms, mx = map(float, m.group(9, 10))
        bins.append([rank, end, num, ms, mx, t, pending])
    return np.array(bins), np.asarray(delay)


def summarize(y, stages, shift=0.0):
    num, ms, mx, t, pending = y[:, 2:].T
    hits = num > 0
    out = []
    for rank, _, c, total, largest, stamp, n in y[hits]:
        low = max(0, total - 0.05 - (c - 1) * (largest + 0.05))
        high = largest + 0.05
        submit, end, _ = stages[int(rank)].T
        t0 = stamp + shift
        p = np.searchsorted(submit, t0, side="right")
        first = np.searchsorted(end, t0, side="right")
        overlap = 0 if p <= first else end[p - 1] - t0
        out.append(
            [
                n,
                c,
                low,
                high,
                overlap * 1000,
                p - first,
                submit[p] - t0,
                end[first] - t0,
            ]
        )
    return np.array(out).reshape(-1, 8)


def report(y, stages, shift=0):
    p0 = y[y[:, 0] == 0]
    assert len(p0)
    a = summarize(p0, stages, shift)
    single = a[a[:, 1] == 1]
    # Restore the rounded total for windows with exactly one synchronization.
    actual = p0[p0[:, 2] == 1, 3]
    overlap = np.minimum(actual, single[:, 4])
    earliest = np.where(single[:, 5] > 0, single[:, 7] * 1e3, 0.0)
    return (
        len(p0),
        int(p0[:, 2].sum()),
        p0[:, 3].sum(),
        len(a),
        int(sum(a[:, 0] > 1)),
        len(single),
        int(sum(single[:, 0] == single[:, 5])),
        actual.sum(),
        overlap.sum(),
        np.minimum(actual, earliest).sum(),
    )


def analyze(name, clock, source, feeds, local):
    rows = np.load(clock / (name + ".69.npz"))["rows"]
    lo = rows[:, 0].min()
    hi = min(lo + 3600, rows[:, 2].max())
    y, lag = window(source / (name + ".cri106" if local else name), lo, hi)
    print(
        name,
        "log lag us",
        len(lag),
        np.percentile(lag * 1e6, [1, 50, 99, 99.9]).round(1),
    )
    if local:
        z = np.load(name + ".phase106.npz")
        ranks = [z["stage" + str(i)] for i in range(8)]
        start = int(z["start"])
        segment = z["segment"]
    else:
        z = stage_log(name)
        ranks = [np.asarray(z["F"][d]) for d in z["ORDER"]]
        start = int(z["A"])
        segment, _ = trace(z, 12)
    for shift in [0, -0.0005, 0.0005]:
        print("P0", shift, np.round(report(y, ranks, shift), 3).tolist())
    feed = np.load(feeds / (name + ".feed.npy"))
    for item in summary(name, segment, feed, start, feed[:, 7::9].max()):
        if item["cohort"] in ("matched", "queue5"):
            print(item)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["clock", "source", "feeds"]:
        p.add_argument(k, type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument(
        "--local",
        action="store_true",
        help="Use local numeric stages and completed CRI extracts",
    )
    a = p.parse_args()
    for name in a.names:
        analyze(name, a.clock, a.source, a.feeds, a.local)
