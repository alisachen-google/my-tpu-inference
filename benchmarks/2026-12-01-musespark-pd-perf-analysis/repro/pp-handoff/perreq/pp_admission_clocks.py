"""Extract numeric PP0 scheduler diagnostics with CRI receipt timestamps.

The server emits recompute records on newly scheduled prompts above a
minimum amount of fresh work. No prompts, request IDs or log text are saved.
"""

import argparse
import collections
import concurrent.futures
import datetime
import gzip
from pathlib import Path
import re

HEADER = rb"^(\S+) (?:stdout|stderr) F \[([0-9-]+ [0-9:]+) PP0 PID\d+\] "
DIAG = re.compile(
    HEADER
    + rb"Recompute diag: rid=(\S+) isl=(\d+) waited=([\d.]+)s full_kv_hit=(-?\d+) swa_branch=\S+ host_promised=(\d+) host_loaded=(\d+) prefix=(\d+) uncached=(\d+) running=(\d+) queue=(\d+)\b"
)


def record(line):
    m = DIAG.match(line)
    if not m:
        return
    cri, old, rid, prompt, wait, *nums = m.groups()
    ts = datetime.datetime.fromisoformat(cri.decode("ascii"))
    if ts.tzinfo is None:
        raise ValueError("Naive timestamp")
    stamp = datetime.datetime.fromisoformat(old.decode("ascii")).replace(
        tzinfo=datetime.timezone.utc
    )
    lag = ts.timestamp() - stamp.timestamp()
    full, promised, loaded, prefix, fresh, running, queue = map(int, nums)
    if prefix + fresh != int(prompt) or not 0 <= float(wait) < 86400:
        raise ValueError("Invalid diagnostic")
    return rid, (
        ts.timestamp(),
        lag,
        int(prompt),
        float(wait),
        full,
        promised,
        loaded,
        prefix,
        fresh,
        running,
        queue,
    )


def extract(path):
    out = []
    count = 0
    with gzip.open(path) as f:
        for line in f:
            if b"Recompute diag:" not in line or b" PP0 PID" not in line:
                continue
            count += 1
            v = record(line)
            if v:
                out.append(v)
    return count, out


def first(rows):
    ids = collections.defaultdict(list)
    for rid, row in rows:
        ids[rid].append(row)
    unique = []
    for seq in ids.values():
        seq.sort()
        if len(seq) > 1 and any(
            b[2] != a[2] or b[0] <= a[0] or b[7] <= a[7] for a, b in zip(seq, seq[1:])
        ):
            continue
        unique.append(seq[0])
    return sorted(unique)


def collect(folder, out, workers):
    paths = list(folder.glob("logs/*/*-prefill-*/sglang-server.0.*.gz"))
    if not paths:
        raise ValueError("Missing prefill server rotations")
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        raw = list(pool.map(extract, paths))
    seen = collections.Counter(rid for _, rs in raw for rid, _ in rs)
    rows = first((rid, v) for _, rs in raw for rid, v in rs)
    if not rows:
        raise ValueError("Missing admission records")
    print(
        folder.name,
        len(paths),
        "seen,parsed,first,in bounds",
        sum(n for n, rs in raw),
        sum(seen.values()),
        len(rows),
        sum(-0.01 <= v[1] < 1.05 for v in rows),
    )
    with out.open("x") as f:
        for v in rows:
            print(*v, sep="\t", file=f)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    collect(args.folder, args.out, args.workers)
