"""Measure PP0 offload lengths in the client's timed interval.

Read private <name>.prefill.gz and <name>.digest.json from stall/. Use the
whole-second timestamps emitted by the scheduler. No identity is exported.
Counts describe events, not unique requests, bytes written or a funnel.
The proposal log suppresses consecutive repeats. A push can span a boundary.
"""

import argparse
from collections import Counter
from datetime import datetime, timedelta
import gzip
import json
from pathlib import Path
import re
import statistics


EVENT = re.compile(
    rb"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) PP0 PID\d+\] "
    rb"\[dram-offload-trace\] ev=push_(proposed|begun|done|stale) "
)
FIELD = re.compile(rb"(\w+)=([^ \r\n]*)")


def inspect(lines, start, seconds, focus=None):
    if seconds <= 0:
        raise ValueError("duration must be positive")
    stop = start + timedelta(seconds=seconds)
    lengths = []
    counts = Counter()
    reasons = Counter()
    sizes = set()
    peaks = []
    focus_events = []
    for line in lines:
        if b"ev=push_" not in line or b" PP0 " not in line[:64]:
            continue
        m = EVENT.match(line)
        if not m:
            continue
        now = datetime.fromisoformat(m[1].decode())
        if not start <= now < stop:
            continue
        kind = m[2].decode()
        f = dict(FIELD.findall(line[m.end() :]))
        length = int(f[b"len"])
        if length <= 0:
            raise ValueError("invalid candidate size")
        counts[kind] += 1
        detail = ""
        if kind == "proposed":
            lengths.append(length)
        elif kind == "begun":
            pages = int(f[b"pages"])
            if pages <= 0 or length % pages:
                raise ValueError("invalid tokens per page")
            sizes.add(length // pages)
            peaks.append(int(f[b"pushes_inflight"]))
        elif kind == "done":
            if f[b"stored"] not in (b"0", b"1"):
                raise ValueError("invalid completion state")
            if f[b"stored"] == b"1":
                counts["stored"] += 1
                counts["stored_tokens"] += length
                detail = "stored"
            else:
                detail = "not_stored"
        elif kind == "stale":
            detail = f[b"reason"].decode()
            if not re.fullmatch("[a-z_]+", detail):
                raise ValueError("invalid reason")
            reasons[detail] += 1
        if length == focus:
            focus_events.append([str(now), kind, detail])
    if not lengths or len(sizes) != 1:
        raise ValueError("missing PP0 proposals or ambiguous page size")
    page = sizes.pop()
    return dict(
        page=page,
        max_inflight=max(peaks),
        distinct=len(set(lengths)),
        unaligned=sum(n % page != 0 for n in lengths),
        minimum=min(lengths),
        median=statistics.median(lengths),
        maximum=max(lengths),
        events=dict(counts),
        stale_reasons=dict(reasons),
        focus=focus_events,
    )


def read(folder, name, focus):
    data = json.loads((folder / f"{name}.digest.json").read_bytes())
    if data["name"] != name:
        raise ValueError("job mismatch")
    with gzip.open(folder / f"{name}.prefill.gz", "rb") as stream:
        return inspect(
            stream, datetime.fromisoformat(data["time"]), data["secs"], focus
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+")
    parser.add_argument("--folder", default=Path("stall"), type=Path)
    parser.add_argument(
        "--length", type=int, help="list events for a size, across all keys"
    )
    args = parser.parse_args()
    for job in args.jobs:
        print(
            json.dumps({"job": job, **read(args.folder, job, args.length)}), flush=True
        )
