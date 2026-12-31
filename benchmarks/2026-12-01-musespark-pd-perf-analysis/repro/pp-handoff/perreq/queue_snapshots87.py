"""Extract timestamped TP0 queue snapshots from local CRI shards.

Only anonymous [UTC seconds, running rows, transfers, waiting requests]
are written. A snapshot can predate a finish. It cannot prove eligibility.
"""

import argparse
import gzip
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

RX = re.compile(
    rb"Decode batch, #running-req: (\d+).*?#transfer-req: (\d+).*?#queue-req: (\d+)"
)


def extract(folder, rank):
    files = sorted(
        p
        for p in folder.rglob("sglang-server.0.*.gz")
        if p.parent.parent.name.endswith("-decode-" + str(rank))
    )
    contributing = set()
    data = []
    for f in files:
        with gzip.open(f, "rb") as r:
            for line in r:
                if b"Decode batch," not in line or b" TP0 " not in line[:125]:
                    continue
                m = RX.search(line)
                if not m:
                    continue
                d = datetime.fromisoformat(
                    line.split(b" ", 1)[0].decode().replace("Z", "+00:00")
                ).astimezone(timezone.utc)
                t = d.hour * 3600 + d.minute * 60 + d.second + d.microsecond / 1e6
                contributing.add(f.parent)
                data.append([t, *map(int, m.groups())])
    if len(contributing) != 1:
        raise ValueError("expected one D worker with decode samples")
    if len(data) < 100 or np.any(np.diff(np.asarray(data)[:, 0]) < 0):
        raise ValueError("unexpected sample stream or midnight crossing")
    return np.array(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("stem")
    p.add_argument("rank", type=int)
    a = p.parse_args()
    data = extract(a.archive / a.stem / "logs", a.rank)
    role = "decode" + (str(a.rank + 1) if a.rank else "")
    np.save(f"{a.stem}.{role}.queue87.npy", data)
    print(
        a.stem,
        role,
        len(data),
        np.round(data[:, 0][[0, -1]], 3),
        np.round(np.median(np.diff(data[:, 0])), 3),
    )
