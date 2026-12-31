"""Profile the work between successive PP forwards on each TPU track.

Input is the flat gzipped Perfetto export. The interval arguments are UTC,
with an explicit date to handle jobs that span midnight. The counters report
aggregate device time. A receive-side multiply may include waiting for data.
Interpret positions only after checking the number and order of payloads in
the corresponding build and identifying the first and last stages.
"""

import argparse
import datetime as dt
import gzip
import json
import re
import statistics
from collections import defaultdict

FORWARD = re.compile(r"(?:muse_spark|unquant)_L[0-9]+_split[0-9]+_fwd")


def utc_us(value):
    instant = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if instant.utcoffset() != dt.timedelta(0):
        raise ValueError("use a UTC timestamp ending in Z")
    return round(instant.timestamp() * 1e6)


def stats(xs):
    if not xs:
        return {"n": 0, "seconds": 0}
    ys = sorted(xs)
    return {
        "n": len(xs),
        "seconds": round(sum(xs) / 1e6, 6),
        "median_us": statistics.median(ys),
        "p95_us": ys[(len(ys) * 95 - 1) // 100],
    }


def summarize(track):
    """Only group fully observed operations between two complete forwards."""
    grouped = defaultdict(list)
    forwards = defaultdict(list)
    multiplies = []
    intervals = []
    prev = None
    overlap = 0
    pending = []
    for start, dur, op in sorted(track):
        if op == "tt_jit_mul":
            multiplies.append(dur)
            pending.append((start, dur))
            continue
        forwards[op].append(dur)
        if prev is not None:
            # A track can report nested or overlapping events. Never infer
            # payload order from overlapping spans.
            cursor = prev
            for t, d in pending:
                if t < cursor:
                    break
                cursor = t + d
            else:
                if cursor <= start:
                    intervals.append(start - prev)
                    grouped[len(pending)].append([d for _, d in pending])
                    cursor = None
            if cursor is not None:
                overlap += 1
        pending = []
        prev = start + dur
    return {
        "forwards": {op: stats(v) for op, v in sorted(forwards.items())},
        "between": stats(intervals),
        "overlap_intervals": overlap,
        "multiplies": stats(multiplies),
        "unpaired_multiplies": len(multiplies)
        - sum(k * len(v) for k, v in grouped.items()),
        "intervals_by_count": {k: len(v) for k, v in sorted(grouped.items())},
        "positions": {
            k: [stats(list(col)) for col in zip(*v)] for k, v in sorted(grouped.items())
        },
    }


def profile(events, start, stop, selector):
    if stop <= start:
        raise ValueError("empty window")
    data = defaultdict(list)
    names = {}
    for e in events:
        if "tid" not in e or selector not in str(e.get("pid", "")):
            continue
        key = (str(e["pid"]), str(e["tid"]))
        if e["ph"] == "M" and e["name"] == "thread_name":
            label = e["args"]["name"]
            if label.startswith("tpu-execution:") and "_TC" in label:
                names[key] = label
        elif e["ph"] == "X" and (
            e["name"] == "tt_jit_mul" or FORWARD.fullmatch(e["name"])
        ):
            t, d = e["ts"], e["dur"]
            if d < 0:
                raise ValueError("negative duration")
            if start <= t and t + d <= stop:
                data[key].append((t, d, e["name"]))
    results = []
    for key in sorted(names.keys() & data.keys()):
        row = summarize(data[key])
        if row["forwards"]:
            results.append({"track": names[key], "tid": key[1], **row})
    if not results:
        raise ValueError("no TPU forward tracks in window")
    return results


def main():
    import ijson

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace")
    p.add_argument("start", type=utc_us)
    p.add_argument("stop", type=utc_us)
    p.add_argument("--selector", default="-0-0-")
    p.add_argument("--tracks", type=int, default=8)
    a = p.parse_args()
    with gzip.open(a.trace) as f:
        rows = profile(
            ijson.items(f, "item", use_float=True), a.start, a.stop, a.selector
        )
    if len(rows) != a.tracks:
        raise ValueError(f"found {len(rows)} tracks, expected {a.tracks}")
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
