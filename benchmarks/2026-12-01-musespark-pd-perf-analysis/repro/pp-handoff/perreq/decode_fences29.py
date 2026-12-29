"""Read disjoint rank-zero fence intervals entirely in the profiled window."""

import collections
import gzip
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def seconds(t):
    h, m, s = map(int, t.split(":"))
    return 3600 * h + 60 * m + s


def sample(pair):
    n, r = pair
    f = Path("stall", n + "." + r + ".gz")
    lo, hi = map(seconds, Path("stall", n + ".collect.txt").read_text().split()[2:5:2])
    c = collections.Counter()
    with gzip.open(f, "rb") as fd:
        for line in fd:
            if b"KV free fence over " not in line or b" TP0 " not in line[:50]:
                continue
            t = seconds(line[12:20].decode())
            d = int(re.search(rb"over (\d+)s", line)[1])
            if t >= hi or t - d < lo + 1:
                continue
            c["n"] += 1
            c["s"] += d
            for key in [
                b"pages held",
                b"non-forward pool allocations",
                b"device syncs",
                b"event syncs",
                b"DMA reads deferred",
                b"forwards formed",
            ]:
                v = re.search(key + rb" (\d+)", line)
                if v:
                    c[key.decode()] += int(v[1])
            for key, pat in [
                ("late", rb"(\d+) after the previous one finished"),
                (
                    "sync_ms",
                    rb"device syncs \d+ \([\d.]+ per allocation, ([\d.]+) ms\)",
                ),
                ("event_ms", rb"event syncs \d+ \(([\d.]+) ms"),
            ]:
                v = re.search(pat, line)
                if v:
                    c[key] += float(v[1])
    print(
        n,
        r,
        dict(c),
        "late%",
        round(100 * c["late"] / c["forwards formed"], 3)
        if c["forwards formed"]
        else "unavailable",
        flush=True,
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as ex:
        list(
            ex.map(
                sample, [(n, r) for n in sys.argv[1:] for r in ["decode", "decode2"]]
            )
        )
