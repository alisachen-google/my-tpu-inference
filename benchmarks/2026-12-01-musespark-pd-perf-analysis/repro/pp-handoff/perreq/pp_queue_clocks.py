"""Collect TP0 decode queue gauge samples with private CRI timestamps.

The transfer gauge includes rooms waiting on prefill. The preallocation
gauge can also include requests waiting for handshake. Neither is the
ready-to-allocate queue returned by the load endpoint.
"""

import argparse
import concurrent.futures
import datetime
import gzip
from pathlib import Path
import re

BATCH = re.compile(
    rb"^(\S+) (?:stdout|stderr) F \[[0-9-]+ [0-9:]+ TP0 PID\d+\] Decode batch, #running-req: (\d+), #full token: (\d+),.*?#prealloc-req: (\d+), #transfer-req: (\d+), #retracted-req: (\d+),.*?#queue-req: (\d+)"
)


def sample(line):
    m = BATCH.search(line)
    if m is None:
        return
    stamp = datetime.datetime.fromisoformat(m[1].decode())
    if stamp.tzinfo is None:
        raise ValueError("Need timezone")
    return (round(stamp.timestamp() * 1e6), *map(int, m.groups()[1:]))


def parse(path):
    obs = []
    with gzip.open(path) as f:
        for line in f:
            if b" TP0 " in line and b"Decode batch," in line:
                row = sample(line)
                if row:
                    obs.append(row)
    return obs


def capture(folder, out, workers):
    files = sorted(folder.glob("logs/*/*/sglang-server.0.*.gz"))
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        roles = {}
        for path in files:
            m = re.search(r"-decode-(\d+)$", path.parent.parent.name)
            if m:
                roles.setdefault(int(m[1]), []).append(path)
        if not roles:
            raise ValueError("No D ranks")
        allrows = []
        for rank, paths in sorted(roles.items()):
            if len({p.parent for p in paths}) != 1:
                raise ValueError("Select a single attempt")
            obs = sorted(row for rows in pool.map(parse, paths) for row in rows)
            if not obs:
                raise ValueError("No queue rows")
            allrows.extend((rank, *v) for v in obs)
            print(folder.name, rank, len(obs), sum(r[5] for r in obs))
        with out.open("x") as f:
            for row in allrows:
                print(*row, file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    capture(a.folder, a.out, a.workers)
