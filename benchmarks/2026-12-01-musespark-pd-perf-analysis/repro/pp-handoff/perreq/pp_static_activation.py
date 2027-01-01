"""Activation screen from PP0 static-load bootstrap and cache attribution.
Retain aggregates only. Attribution after the first checkpoint is a proxy.
"""

import csv
import gzip
import re
import sys
from collections import Counter
from pathlib import Path


def scan(path):
    h = {}
    seen = set()
    c = Counter()
    pat = re.compile(rb"([a-z_]+)=([^ ,\r\n]+)")
    counter = 0
    with gzip.open(path, "rb") as stream:
        for line in stream:
            if b" PP0 " not in line:
                continue
            if b"Prefill batch," in line:
                counter += 1
                continue
            if b"Recompute diag:" in line:
                a = dict(pat.findall(line))
                if b"host_loaded" in a:
                    c["diag"] += 1
                    if int(a[b"host_loaded"]) > int(a[b"host_promised"]):
                        c["unmasked"] += 1
                continue
            if not (b"ev=bootstrap " in line or b"ev=admit " in line):
                continue
            a = dict(pat.findall(line))
            key = (a[b"room"], a[b"sid"])
            p, d, t = [int(a[k]) for k in (b"prompt", b"device", b"host")]
            if p < 1024:
                continue
            if a[b"ev"] == b"bootstrap":
                if key in h and h[key][:3] != (p, d, t):
                    c["alternate"] += 1
                h[key] = (p, d, t, counter)
                continue
            if key in seen:
                c["duplicate"] += 1
                continue
            seen.add(key)
            c["admissions"] += 1
            if key not in h or h[key][0] != p:
                continue
            _, bd, bh, first = h[key]
            short = p - d - t < 4096
            c["pairs"] += 1
            c["host"] += int(t > 0)
            c["short"] += int(short)
            c["short_host"] += int(t > 0 and short)
            c["window_only"] += int(d > 0 and bd == 0 and t == bh == 0 and short)
            c["short_gained"] += int(d + t > bd + bh and short)
            c["short_inflight"] += int(short and counter > first + 1)
            if d > 0 and bd == 0 and t == bh and bh > 0:
                c["stable"] += 1
                c["stable_short"] += int(short)
                c["stable_long"] += int(not short)
                c["possible"] += int(short and counter > first + 1)
    fields = "admissions pairs alternate duplicate host short short_host short_gained short_inflight window_only stable stable_short stable_long possible diag unmasked".split()
    return dict(run=path.name.split(".")[0], **{k: c[k] for k in fields})


if __name__ == "__main__":
    w = None
    for f in sys.argv[1:]:
        r = scan(Path(f))
        if w is None:
            w = csv.DictWriter(sys.stdout, fieldnames=list(r), lineterminator="\n")
            w.writeheader()
        w.writerow(r)
        sys.stdout.flush()
