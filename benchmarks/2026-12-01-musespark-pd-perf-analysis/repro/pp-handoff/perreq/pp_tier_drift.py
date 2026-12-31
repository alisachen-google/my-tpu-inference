"""Compare HBM and host coverage at bootstrap exit with first admission, within same observed request."""

import collections as c
import gzip
import re
import sys
from pathlib import Path


def report(n):
    tag = " TP0 EP0 " if "spep" in n else " PP0 "
    stamp = lambda s: sum(int(t) * k for t, k in zip(s.split(":"), (3600, 60, 1)))
    a, b = map(
        stamp,
        re.findall(r"\d+:\d+:\d+", Path("stall/" + n + ".collect.txt").read_text()),
    )
    assert a < b
    pending = {}
    miss = c.Counter()
    seen = set()
    rows = []
    for line in gzip.open(Path("stall", n + ".prefill.gz"), "rt", errors="ignore"):
        if tag not in line[:60] or "[dram-offload-trace]" not in line:
            continue
        if "ev=bootstrap " not in line and "ev=admit " not in line:
            continue
        s = stamp(line[12:20])
        d = dict(re.findall(r"(\w+)=(\S+)", line))
        i = d["room"]
        if d["ev"] == "bootstrap":
            if i in pending:
                miss["duplicate boot"] += 1
            pending[i] = (s, d)
            continue
        pair = pending.pop(i, None)
        if not a <= s < b:
            continue
        if i in seen:
            miss["duplicate admit"] += 1
            continue
        seen.add(i)
        if not pair:
            miss["missing"] += 1
            continue
        start, f = pair
        if f["sid"] != d["sid"] or f["prompt"] != d["prompt"]:
            miss["mismatch"] += 1
            continue
        if f["device"] == "-" or f["host"] == "-":
            miss["no_lookup"] += 1
            continue
        x, y, u, v, w = map(
            int, (f["device"], f["host"], d["device"], d["host"], d["prompt"])
        )
        if x + y > w or u + v > w:
            miss["badlen"] += 1
            continue
        # [0,x) was HBM, [u,u+v) is now served from host, regardless of total delta.
        dem = max(min(x, u + v) - u, 0)
        lost_dev = max(0, x - (u + v))
        lost_all = max(0, x + y - u - v)
        pro = max(0, min(x + y, u) - x)
        rows.append(
            dict(
                elapsed=s - start,
                prompt=w,
                t=s - a,
                boot_d=x,
                boot_h=y,
                d=u,
                h=v,
                dem=dem,
                lost_dev=lost_dev,
                lost=lost_all,
                pro=pro,
                extra=max(0, u + v - x - y),
                rec=int(f.get("recalled", 0)),
                ahead=len(pending),
            )
        )
    print(n, len(seen), len(rows), dict(miss))
    if not rows:
        return

    def aggregate(g):
        cts = {
            k: sum(q[k] for q in g)
            for k in [
                "boot_d",
                "boot_h",
                "d",
                "h",
                "dem",
                "lost_dev",
                "lost",
                "pro",
                "extra",
            ]
        }
        return [
            len(g),
            sum(q["dem"] > 0 for q in g),
            sum(q["lost"] > 0 for q in g),
            *cts.values(),
            round(100 * cts["dem"] / max(1, cts["h"]), 2),
            round(100 * cts["dem"] / max(1, cts["boot_d"]), 2),
        ]

    print("all", aggregate(rows))
    print(
        "delay",
        [
            (
                h,
                aggregate([r for r in rows if lo <= r["elapsed"] < hi])[:4]
                + [sum(r["dem"] for r in rows if lo <= r["elapsed"] < hi)],
            )
            for lo, hi, h in [
                (-5, 2, "<2"),
                (2, 6, "2-5"),
                (6, 11, "6-10"),
                (11, 100000, "11+"),
            ]
        ],
    )
    print(
        "lost",
        sorted([q["lost"] for q in rows], reverse=True)[:5],
        "dem",
        sorted([q["dem"] for q in rows], reverse=True)[:5],
        "recalled",
        aggregate([r for r in rows if r["rec"]]),
    )


if __name__ == "__main__":
    print(
        "Rows with counts, HBM and host at exit then admission, HBM to host, HBM lost, total lost, host to HBM, added, demoted % of host at admission and of HBM at exit"
    )
    for n in sys.argv[1:]:
        report(n)
