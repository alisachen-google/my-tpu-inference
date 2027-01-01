"""Aggregate matched per-rank diagnostic intervals and merged HiCache submissions."""

import argparse
import csv
import gzip
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from pp_cache_wait import seconds


def aggregate(n, folder):
    start, end = map(
        seconds,
        re.search(
            r"timed window (\d\d:\d\d:\d\d) to (\d\d:\d\d:\d\d)",
            (folder / (n + ".collect.txt")).read_text(),
        ).groups(),
    )
    span = (end - start) % 86400
    counters = defaultdict(Counter)
    seen = set()
    with gzip.open(folder / (n + ".prefill.gz"), "rb") as f:
        for line in f:
            if (
                b"Cache DMA queued over" not in line
                and b"Cache wait diag over" not in line
            ):
                continue
            m = re.match(
                rb"^\[20[0-9-]+ (\d\d:\d\d:\d\d) ((?:PP|TP)\d+).*?PID\d+\] Cache (DMA queued|wait diag) over (\d+)s: (.*)",
                line,
            )
            if not m:
                continue
            stamp, rank, kind, dur, msg = [
                x.decode("utf8", "ignore") for x in m.groups()
            ]
            delta = (seconds(stamp) - start) % 86400
            if not int(dur) + 1 <= delta <= span - 1:
                continue
            key = (rank, stamp, kind)
            assert key not in seen, key
            seen.add(key)
            c = counters[rank]
            if kind == "DMA queued":
                c["dma_reports"] += 1
                c["dma_secs"] += int(dur)
                c.update({k: int(v) for k, v in re.findall(r"([\w.]+)=(\d+)", msg)})
            else:
                c["reports"] += 1
                c["secs"] += int(dur)
                for k, v, t in re.findall(r"(\w+) (\d+) / (\d+) ms", msg):
                    c[k] += int(v)
                    c[k + "_ms"] += int(t)
                for k, v in re.findall(
                    r"(\w+) (\d+)", msg.split("; tokens: ")[1].split(";")[0]
                ):
                    c[k + "_tokens"] += int(v)
    for rank, c in sorted(counters.items()):
        yield dict(job=n, rank=rank, **c)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=Path("stall"))
    p.add_argument("jobs", nargs="+")
    args = p.parse_args()
    rows = [r for n in args.jobs for r in aggregate(n, args.folder)]
    w = csv.DictWriter(
        sys.stdout,
        fieldnames=["job", "rank"]
        + sorted(set.union(*(set(x) for x in rows)) - {"rank", "job"}),
        lineterminator="\n",
    )
    w.writeheader()
    w.writerows(rows)
