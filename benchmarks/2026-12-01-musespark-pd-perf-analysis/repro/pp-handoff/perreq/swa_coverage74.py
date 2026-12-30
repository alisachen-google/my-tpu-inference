"""Exposure to page-aligned sliding-window tiles in one physical PP8 run.

Only use positive cached counts with one live row. Continuations suppress
earlier chunk hits and packed steps conflate multiple offsets. Treat both
as unknown. Timings include all PP0 work in that step, not isolated SWA.
"""

import argparse
import math
from collections import Counter, defaultdict
import json
from pathlib import Path
from pp_dispatch30 import stages
from pp_shape43 import align, load_details


def tiles(prefix, query, shift, *, bq=512, bkv=1024, window=2048, page=256):
    if (
        query < 1
        or prefix < 0
        or min(page, bq, bkv, window) < 1
        or window % bkv
        or bkv % bq
        or bkv % page
    ):
        raise ValueError("unsupported dimensions")
    offset = (
        prefix % bkv
        if shift and math.gcd(page, bq) > 1 and prefix >= window and prefix % page == 0
        else 0
    )
    for i in range(0, query, bq):
        left = max(0, prefix + i - window + 1)
        right = prefix + min(i + bq, query)
        lo = (left - offset) // bkv
        hi = (right - offset + bkv - 1) // bkv
        if lo < 0 or hi <= lo:
            raise ValueError("invalid tile range")
        yield tuple(offset + j * bkv for j in range(lo, hi))


def work(cached, new, move):
    visits = 0
    mixed = 0
    for row in tiles(cached, new, move):
        visits += len(row)
        mixed += sum(x < cached < x + 1024 for x in row)
    return visits, mixed


def summarize(rows):
    out = defaultdict(Counter)
    for r, n, q, p, queue, sec, _ in rows:
        keys = ["all"]
        c = Counter(steps=1, seconds=sec, tokens=q)
        if n != 1:
            keys += ["packed"]
        elif p == 0:
            keys += ["zero_or_continuation"]
        else:
            k, m = work(p, q, False)
            f, b = work(p, q, True)
            if f > k or b > m:
                raise ValueError("more work after shift")
            c.update(old=k, new=f, mixed_before=m, mixed_after=b)
            keys += ["known"]
            if p >= 2048 and p % 256 == 0:
                keys += ["eligible", f"phase_{p % 1024}"]
                if p % 1024:
                    keys += ["changed", f"changed_{r}"]
                    if b:
                        raise ValueError("remaining boundary tile")
                    if f < k:
                        keys += ["fewer"]
            if r == 8192:
                keys += ["known8192"]
                if q == 8192:
                    keys += ["full8192"]
        for name in keys:
            out[name].update(c)
    if out["all"]["steps"] != sum(
        out[g]["steps"] for g in ("packed", "zero_or_continuation", "known")
    ):
        raise ValueError("overlapping groups")
    return dict(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    args = ap.parse_args()
    g, info = load_details(stages(args.name), Path("stall", args.name + ".prefill.gz"))
    result = summarize(align(g, info, 1024))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
