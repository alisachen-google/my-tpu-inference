"""Index private anonymous backup event sizes and UTC times by sequence.
The CRI timestamp is a proxy for the event time and can include buffer delay.
One same-day 1P2D attempt with either PP0 or TP0 as the prefill root.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
from pathlib import Path
import re


def index(args):
    folder, output, name, role = args
    inputs = sorted(
        (folder / name / "logs").glob("*-" + role + "/*/sglang-server.0.*.gz")
    )
    assert inputs and len(set(x.parent for x in inputs)) == 1
    markers = (
        (b"ev=push_begun ", b"ev=push_done ")
        if role == "prefill-0"
        else (b"ev=store_push ",)
    )
    result = []
    senders = set()
    for path in inputs:
        with gzip.open(path) as f:
            for line in f:
                if b"ev=" not in line or (
                    b" TP0 " not in line[:130] and b" PP0 " not in line[:130]
                ):
                    continue
                if (
                    not any(m in line for m in markers)
                    or b"[dram-offload-trace]" not in line
                ):
                    continue
                d = datetime.fromisoformat(
                    line.split(b" ", 1)[0].decode().replace("Z", "+00:00")
                ).astimezone(timezone.utc)
                ts = (d.hour * 60 + d.minute) * 60 + d.second + d.microsecond / 1e6
                v = dict(re.findall(rb"\b(\w+)=([^ \r\n]+)", line))
                senders.add(v.get(b"prefill", b"0"))
                if len(senders) > 1:
                    raise ValueError("multiple prefill senders")
                result.append(
                    (
                        ts,
                        v[b"ev"].decode(),
                        int(v[b"seq"]),
                        int(v.get(b"len", 0)),
                        int(v.get(b"new_pages", -1)),
                        int(v.get(b"stored", v.get(b"result") == b"stored")),
                        float(v.get(b"secs", 0)),
                    )
                )
    if any(a[0] > b[0] for a, b in zip(result, result[1:])):
        raise ValueError("check for clock jumps")
    with (output / (name + "." + role + ".backups")).open("w") as dst:
        for values in result:
            print(*values, file=dst)
    return name, role, len(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("names", nargs="+")
    a = p.parse_args()
    with ProcessPoolExecutor(max_workers=3) as workers:
        for row in workers.map(
            index,
            [
                (a.folder, a.output, n, r)
                for n in a.names
                for r in ["prefill-0", "decode-0", "decode-1"]
            ],
        ):
            print(*row, flush=True)
