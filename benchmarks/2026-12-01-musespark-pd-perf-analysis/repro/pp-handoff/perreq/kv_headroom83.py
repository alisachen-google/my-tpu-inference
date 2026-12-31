"""Evaluate D-cache sizes conditional on headroom actually materializing.

Uses two observed pool layouts, eight-page window alignment and an optional
fixed increase to the *static* budget. Sharing post-allocation weights alone
cannot resize the KV pools. Only aggregate statistics are printed.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from output_tail72 import client_lengths, extend, replay


def estimate(full, window, divisor, extra_mib):
    if (
        full <= 0
        or window <= 0
        or full % 256
        or window % 2048
        or window != full // (16 * 2048) * 2048
        or divisor not in (16, 64)
        or extra_mib < 0
    ):
        raise ValueError("unrecognized alignment or budget")
    # The hybrid solver charges unrounded SWA cells before page alignment.
    # Recover a lower bound on that original budget from full tokens.
    # Discard unknown sub-page headroom once, then align the final SWA pool.
    budget = full * (4096 + 14336 // 16) + (extra_mib << 20)
    n = budget // (4096 + 14336 // divisor) // 256 * 256
    w = n // (divisor * 2048) * 2048
    assert n * 4096 + w * 14336 <= budget
    return n, w


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("index", type=Path)
    ap.add_argument("client", type=Path)
    a = ap.parse_args()
    lengths = client_lengths(a.client)
    g = [extend(r, lengths) for r in json.loads(a.index.read_bytes())]
    for full, window in ((6614784, 411648), (7658240, 477184)):
        for ratio in (16, 64):
            for delta in (0, 970, 1240):
                n, w = estimate(full, window, ratio, delta)
                r = Counter()
                for group in g:
                    r.update(replay(group, n, "minus"))
                if not delta:
                    base = r["incoming"]
                print(
                    json.dumps(
                        dict(
                            initial=full,
                            divisor=ratio,
                            extra_mib=delta,
                            full=n,
                            window=w,
                            incoming=r["incoming"],
                            ge_256_pages=r["large"],
                            overcommit=r["overcommit"],
                            change=round(100 * (r["incoming"] / base - 1), 3),
                        )
                    )
                )
