"""Screen PP0 long recomputes for aligned FULL boundaries beyond used windows.

Windows are UTC, at integer-second resolution, [start,stop). Count each
request's first observed qualifying diagnostic once per window. Threshold
and diagnostic verbosity belong to the source configuration. Never sum the
ranks: the same request runs at every stage. Gaps are an opportunity bound
in this subset, not all fresh tokens or necessarily recoverable work.
"""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re

LOG = re.compile(
    rb"\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d) PP(\d+) PID\d+\] (Recompute diag: rid=|SWA drop diag:)"
)
FIELDS = re.compile(rb"(\w+)=(\S+)")
COLS = ("isl", "full_kv_hit", "swa_branch", "prefix", "uncached")
REQUIRED = set(COLS) | {"rid"}


def stamp(clock):
    h, m, s = map(int, clock.split(":"))
    if not (0 <= h < 24 and 0 <= m < 60 and 0 <= s < 60):
        raise ValueError("Bad time of day")
    return h * 3600 + m * 60 + s


def scan(rows, lo, hi):
    if lo == hi:
        raise ValueError("No timed interval")
    seen = set()
    stats = Counter()
    drop = Counter()
    errors = Counter()
    causes = Counter()
    counts = Counter()
    for line in rows:
        if b"Recompute diag: rid=" not in line and b"SWA drop diag:" not in line:
            continue
        marks = list(LOG.finditer(line))
        for i, m in enumerate(marks):
            at = stamp(m[1].decode())
            if (at - lo) % 86400 >= (hi - lo) % 86400:
                continue
            rank = int(m[2])
            end = marks[i + 1].start() if i + 1 < len(marks) else len(line)
            body = line[m.start(3) : end]
            if m[3].startswith(b"SWA"):
                if b"error " in body or b"node=" not in body:
                    errors[rank] += 1
                else:
                    drop[rank] += 1
                continue
            if rank != 0:
                continue
            d = {k.decode(): v.decode() for k, v in FIELDS.findall(body)}
            if not REQUIRED.issubset(d):
                stats["broken"] += 1
                continue
            if d["rid"] in seen:
                stats["continuations"] += 1
                continue
            seen.add(d["rid"])
            isl, hit, branch, prefix, fresh = [
                int(d[k]) if d[k] != "None" else None for k in COLS
            ]
            if isl != prefix + fresh or min(prefix, hit, fresh) < 0 or hit > isl:
                raise ValueError("Invalid request lengths")
            stats.update(requests=1, fresh=fresh)
            if branch is None or branch <= prefix:
                continue
            if branch > hit:
                raise ValueError("Branch beyond FULL")
            gap = branch - prefix
            stats.update(
                branches=1,
                gap=gap,
                from_zero=int(prefix == 0),
                from_zero_gap=gap if prefix == 0 else 0,
            )
            counts[gap] += 1
            detail = d.get("tail", "").split("|", 1)[0].split(":")
            if len(detail) > 4:
                causes["/".join(detail[3:5])] += 1
    return dict(
        stats=stats,
        drop=drop,
        diagnostic_errors=errors,
        tier=causes,
        gap_frequency=counts,
    )


def read(path, name):
    header = (path / (name + ".collect.txt")).read_text().splitlines()[0].split()
    if header[:2] != ["timed", "window"] or header[3] != "to":
        raise ValueError("Missing measurement window")
    with gzip.open(path / (name + ".prefill.gz")) as f:
        return scan(f, stamp(header[2]), stamp(header[4]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stall", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial

    total = Counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for n, r in zip(args.names, pool.map(partial(read, args.stall), args.names)):
            total.update(r["stats"])
            print(n, json.dumps(r, sort_keys=True), flush=True)
    print("sum", json.dumps(total, sort_keys=True))
