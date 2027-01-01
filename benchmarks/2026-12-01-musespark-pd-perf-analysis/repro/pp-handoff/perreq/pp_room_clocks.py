"""Extract numeric PP0 / TP0 markers from CRI rotations in a private archive.

CRI timestamps refer to host log emission. The server timestamp has only
second precision. Keep the lag to check agreement. Never infer DMA timings
from the gap between prefill admission and the client first token.
"""

import argparse
import collections
import concurrent.futures
import datetime
import gzip
import json
from pathlib import Path
import re

EVENTS = (
    "store_offer",
    "bootstrap",
    "admit",
    "recall_decision",
    "recall_done",
    "decode_join",
)
STAMP = re.compile(
    rb"^(\S+) (?:stdout|stderr) F \[([0-9-]+ [0-9:]+) (PP0|TP0) PID\d+\] \[dram-offload-trace\] ev=(\w+) "
)
FIELDS = re.compile(
    rb"\b(room|host|device|prompt|offered_pages|pages|recalled|decision|join_ns|transfer_us|wait_us|running|arrival|admitted|waiting)=(\S+)"
)


def record(line):
    m = STAMP.match(line)
    if not m:
        return
    cri, log, rank, ev = (v.decode("ascii") for v in m.groups())
    if ev not in EVENTS:
        return
    if (rank == "TP0") != (ev in ("store_offer", "decode_join")):
        return
    fields = dict((k.decode(), v.decode()) for k, v in FIELDS.findall(line))
    room = fields.pop("room", None)
    if not room or not room.isdigit() or room == "0":
        return
    ts = datetime.datetime.fromisoformat(cri)
    if ts.tzinfo is None:
        raise ValueError("Timestamp without timezone")
    old = datetime.datetime.fromisoformat(log).replace(tzinfo=datetime.timezone.utc)
    return room, ev, ts.timestamp(), old.timestamp(), fields


def extract(path):
    rows = []
    with gzip.open(path) as f:
        for line in f:
            if b"[dram-offload-trace]" not in line:
                continue
            row = record(line)
            if row:
                rows.append(row)
    return rows


def collect(folder, out, workers):
    paths = list(folder.glob("logs/*/*/sglang-server.0.*.gz"))
    if not paths:
        raise ValueError("Missing CRI rotations")
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        rows = sorted(
            (r for v in pool.map(extract, paths) for r in v), key=lambda v: v[2]
        )
    if not rows:
        raise ValueError("No events")
    count = collections.Counter(r[1] for r in rows)
    positive = sum(1 for v in count.values() if v)
    if positive < 3:
        raise ValueError("Missing one or more expected roles")
    lag = [round((r[2] - r[3]) * 1000, 3) for r in rows]
    print(
        folder.name,
        len(paths),
        dict(count),
        "clock skew range (ms)",
        min(lag),
        max(lag),
        "outside same second",
        sum(not 0 <= d < 1000 for d in lag),
    )
    with out.open("x") as f:
        for r in rows:
            print(json.dumps(r, separators=(",", ":")), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    collect(a.folder, a.out, a.workers)
