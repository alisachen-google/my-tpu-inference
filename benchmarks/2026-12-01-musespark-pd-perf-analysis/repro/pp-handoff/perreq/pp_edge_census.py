"""Count visible and scheduled QK entries at page-aligned edges of PP prefill.
Inputs are unambiguous per-step row fits. Each key/query tile is counted once
per attention call and per query head. Count both existing triangle dispatch
and the short groups of a partial global block. No elapsed time is predicted.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

KV, CHUNK, COMPUTE = 1024, 128, 32
PROFILES = {
    "swa": (
        512,
        2048,
        (0, 512, 2048, 2560),
        (-256, 2816, 256, 2304, 768, 1792),
        (2, 4, 6),
    ),
    "global": (1024, None, (0,), (-768, -512, -256, 256, 512, 768), (1, 2, 3, 6)),
}


def area(r, b, w):
    """Number of QK entries after the static crop, including masked boundary chunks."""
    a = 0
    for i in range(0, b, COMPUTE):
        for j in range(0, KV, CHUNK):
            lo = r + i - (j + CHUNK - 1)
            hi = r + i + COMPUTE - 1 - j
            if hi >= 0 and (w is None or lo < w):
                a += COMPUTE * CHUNK
    return a


def blocks(rows, b, w):
    """Vectorize over query blocks, counting whole key histories by division."""
    step, p, n = rows.T
    if (p < 0).any() or (n <= 0).any() or (p % 256).any():
        raise ValueError("Expected page-aligned prefixes and positive query counts")
    times = (n + b - 1) // b
    i = np.repeat(np.arange(len(n)), times)
    within = np.arange(len(i)) - np.repeat(np.cumsum(times) - times, times)
    q = p[i] + within * b
    live = np.minimum(n[i] - within * b, b)
    assert live.min() > 0 and live.sum() == n.sum()
    start = np.maximum(0, q + 1 - w) // KV if w else np.zeros_like(q)
    end = (q + live - 1) // KV + 1
    assert (end > start).all()
    # A clear key tile must be visible to every query, even on a partial block.
    first_clear = np.maximum(start, (q + b - w + KV - 1) // KV) if w else start
    clear = np.maximum(0, (q + 1) // KV - first_clear)
    assert (clear <= end - start).all()
    padded = (
        np.where(live <= 512, (live + 255) // 256 * 256, b)
        if w is None
        else np.full_like(live, b)
    )
    return i, q, live, start, end, clear, padded


def work(rows, kind):
    b, w, original, candidates, counts = PROFILES[kind]
    i, q, live, start, end, clear, padded = blocks(rows, b, w)
    base = padded * (end - start) * KV
    accounted = clear.copy()
    savings = []
    for r in (*original, *candidates):
        k = (q - r) // KV
        seen = ((q - r) % KV == 0) & (k >= start) & (k < end)
        accounted += seen
        hit = seen & (live == b)
        delta = b * KV - area(r, b, w)
        if r in original:
            base -= delta * hit
        else:
            savings.append((r, hit, delta))
    if not np.array_equal(accounted, end - start):
        raise ValueError("Unclassified boundary tile")
    assert np.all(base > 0)
    return i, end - start, clear, base, savings


def total(name, src, kind):
    x = src["x"]
    rows = src["rows"].astype(np.int64)
    step, p, w = rows.T
    used = np.bincount(step, weights=w, minlength=len(x))
    ok = used > 0
    assert np.array_equal(used[ok], x[ok, 2])
    i, keys, clear, base, savings = work(rows, kind)
    batches = step[i]
    b, window, _, offsets, counts = PROFILES[kind]
    cumulative = np.zeros_like(keys)
    hits = np.zeros_like(keys)
    for j, (r, hit, delta) in enumerate(savings, 1):
        cumulative += hit * delta
        hits += hit
        if j not in counts:
            continue
        assert np.all(cumulative < base)
        assert np.all(hits <= keys - clear)
        selected = np.bincount(batches, weights=hits, minlength=len(x)) > 0
        yield dict(
            run=name,
            kind=kind,
            edges=j,
            selected=int(j == (4 if window else 2)),
            resolved_steps=ok.sum(),
            excluded_steps=(~ok).sum(),
            rows=len(rows),
            query_tokens=w.sum(),
            query_blocks=len(keys),
            key_tiles=keys.sum(),
            clear_tiles=clear.sum(),
            changed_tiles=hits.sum(),
            affected_steps=selected.sum(),
            pp0_forward_ms=round(float(x[ok, 10].sum()), 3),
            affected_forward_ms=round(float(x[selected, 10].sum()), 3),
            qk_before=base.sum(),
            qk_after=(base - cumulative).sum(),
            pct_less=round(100 * cumulative.sum() / base.sum(), 6),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", nargs="+", type=Path)
    opts = parser.parse_args()
    out = None
    for p in opts.tables:
        with np.load(p, allow_pickle=False) as src:
            for kind in PROFILES:
                for d in total(p.name.removesuffix(".rows.npz"), src, kind):
                    if out is None:
                        out = csv.DictWriter(
                            sys.stdout, fieldnames=d, lineterminator="\n"
                        )
                        out.writeheader()
                    out.writerow(d)


if __name__ == "__main__":
    main()
