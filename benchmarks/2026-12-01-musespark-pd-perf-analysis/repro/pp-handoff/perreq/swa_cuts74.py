"""Chunk-boundary sensitivity using observed P admissions.

These synthetic cuts preserve each admitted prefix and fresh token count.
They are not assignments of actual packed steps or timings. All later full
chunks in each scenario use the run's observed maximum batch size.
"""

from pathlib import Path
import argparse
import json
from collections import Counter
import numpy as np
from swa_coverage74 import work


def estimate(a, maximum, shorten):
    if maximum <= shorten or maximum % 1024 or shorten < 0 or shorten % 256:
        raise ValueError("expected a full aligned chunk and a shorter page boundary")
    stats = Counter()
    for n, d, h, extra in a[:, 5:9]:
        p = int(d + h)
        n = int(n)
        if p % 256 or extra < 1 or p + extra != n:
            raise ValueError("unexpected prompt length or prefix")
        limit = maximum - shorten if extra > maximum else maximum
        stats["requests"] += 1
        while p < n:
            size = min(limit, n - p)
            old, m = work(p, size, False)
            new, r = work(p, size, True)
            stats.update(
                old=old,
                new=new,
                boundary=m,
                remain=r,
                tokens=size,
                cuts=1,
                changed=int(m != r),
                fewer=int(new < old),
            )
            p += size
            limit = maximum
    stats["drop_pct"] = round(100 * (1 - stats["new"] / stats["old"]), 3)
    return dict(stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    args = ap.parse_args()
    with np.load(args.input, allow_pickle=False) as d:
        maximum = int(d["batches"][:, 2].max())
        for cut in range(0, 1024, 256):
            print(
                json.dumps(
                    dict(
                        maximum=maximum,
                        first_reduction=cut,
                        **estimate(d["rows"], maximum, cut),
                    )
                )
            )


if __name__ == "__main__":
    main()
