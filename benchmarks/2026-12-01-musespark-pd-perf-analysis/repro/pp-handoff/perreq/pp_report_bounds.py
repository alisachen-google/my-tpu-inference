"""Bound rates over a shared wall interval from cumulative benchmark samples.

One uninterrupted profiling attempt per file. Samples bracketing an endpoint
bound the cumulative counter. Keep each counter monotone. No client identifiers,
prompts, model text or latency percentiles are read. Times in UTC seconds.
"""

import re
from pathlib import Path
import sys
import bisect
import math


def parse(text):
    rows = []
    pending = None
    for s in text.splitlines():
        m = re.search(
            r"^(\d\d):(\d\d):(\d\d\.\d+) INFO\s+\[realtime (?:\d+:){1,2}\d+ profiling\]",
            s,
        )
        if m:
            h, mn, x = m.groups()
            pending = (int(h) * 3600 + int(mn) * 60 + float(x),)
        elif pending is not None:
            vals = re.search(r"\bdone=([0-9,]+)\s+ok=([0-9,]+)\s+err=([0-9,]+)", s)
            pair = re.search(r"\btot\s+in=([0-9,]+)\s+out=([0-9,]+)", s)
            if vals:
                done, ok, err = [int(i.replace(",", "")) for i in vals.groups()]
                if err or ok != done:
                    raise ValueError("unsuccessful attempts")
                pending = pending[:1] + (ok,)
            if pair:
                if len(pending) != 2:
                    raise ValueError("no counts")
                inp, out = [int(i.replace(",", "")) for i in pair.groups()]
                rows.append((*pending, inp + out, out))
                pending = None
    if len(rows) < 2:
        raise ValueError("insufficient samples")
    for p, q in zip(rows, rows[1:]):
        if p[0] >= q[0] or any(v > u for v, u in zip(p[1:], q[1:])):
            raise ValueError("clock or counter rollback")
    return rows


def bounds(rows, start, end, chips):
    times = [a[0] for a in rows]
    if (
        not (times[0] <= start < end <= times[-1])
        or not math.isfinite(chips)
        or chips <= 0
    ):
        raise ValueError("unsupported interval")
    l0 = bisect.bisect_right(times, start) - 1
    l1 = bisect.bisect_left(times, start)
    r0 = bisect.bisect_right(times, end) - 1
    r1 = bisect.bisect_left(times, end)
    out = []
    for i in (1, 2, 3):
        scale = 1 if i == 1 else chips * (end - start)
        out.append(
            (
                max(0, rows[r0][i] - rows[l1][i]) / scale,
                (rows[r1][i] - rows[l0][i]) / scale,
            )
        )
    return out


def diff(a, b):
    if any(x[0] <= 0 for x in a + b):
        raise ValueError("cannot bound ratio")
    return [
        (100 * (lo / hi2 - 1), 100 * (hi / lo2 - 1))
        for (lo, hi), (lo2, hi2) in zip(a, b, strict=True)
    ]


if __name__ == "__main__":
    aa, bb = [parse(Path(f).read_text()) for f in sys.argv[1:3]]
    print([(len(x), x[0][0], x[-1][0], x[-1][1]) for x in (aa, bb)])
    for trim in (0, 120, 300, 600):
        start = max(aa[0][0], bb[0][0]) + trim
        end = min(aa[-1][0], bb[-1][0])
        a, b = [bounds(x, start, end, 12) for x in (aa, bb)]
        print(
            round(start, 3),
            round(end, 3),
            *[[tuple(round(z, 2) for z in v) for v in y] for y in (a, b, diff(a, b))],
        )
