#!/usr/bin/env python3
"""route_hist.py <log or log.gz> [--tp 8] [--no-fit]

Reads the ROUTEHIST lines the SP + TP prefill writes under SGLANG_TPU_MUSE_ROUTE_HIST
(one line per layer and logged batch: batch=, rows=, live=, top_k=, layer=, sum=, counts=<per-expert
pair counts of the batch's live rows>) and prints, per layer and overall:

  eff      effective experts, 1 / sum(p^2) over the layer's pooled counts
  hot/mean pairs of the hottest expert over the mean expert
  contig   rows per rank, max / mean, experts placed in contiguous blocks (what SP + EP does today)
  snake    the same with experts dealt to ranks by pooled popularity (hottest first, snake order)
  skew     the MUSE_PP_ROUTE_SKEW value whose simulated histogram is closest (sorted shares, L1)

contig / snake are given on the pooled counts and as mean / p90 over single batches (the
placement is fixed from the pooled counts, the load is per batch). Pure Python, no numpy.
"""
import gzip
import heapq
import math
import random
import re
import sys

LINE = re.compile(
    r"ROUTEHIST batch=(\d+) rows=(\d+) live=(-?\d+) top_k=(\d+) layer=(\d+) sum=(\d+) counts=([\d,]+)"
)
SKEWS = (0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0)


def read(path):
    op = gzip.open if path.endswith(".gz") else open
    out = {}  # layer -> list of (batch, live, counts)
    bad = 0
    with op(path, "rt", errors="ignore") as f:
        for line in f:
            m = LINE.search(line)
            if not m:
                continue
            batch, rows, live, k, layer, tot = (int(m.group(i)) for i in range(1, 7))
            counts = [int(x) for x in m.group(7).split(",")]
            if sum(counts) != tot or (live >= 0 and tot != live * k):
                bad += 1
            out.setdefault(layer, []).append((batch, live, counts))
    return out, bad


def eff(counts):
    tot = sum(counts)
    return tot * tot / max(1, sum(c * c for c in counts))


def hot(counts):
    return max(counts) / max(1e-9, sum(counts) / len(counts))


def snake_place(popularity, tp):
    """expert -> rank: experts by popularity, hottest first, dealt in snake order."""
    order = sorted(range(len(popularity)), key=lambda e: -popularity[e])
    rank = [0] * len(popularity)
    for i, e in enumerate(order):
        rnd, pos = divmod(i, tp)
        rank[e] = pos if rnd % 2 == 0 else tp - 1 - pos
    return rank


def rank_ratio(counts, rank_of, tp):
    load = [0] * tp
    for e, c in enumerate(counts):
        load[rank_of[e]] += c
    return max(load) / max(1e-9, sum(load) / tp)


def shares(counts):
    tot = max(1, sum(counts))
    return sorted((c / tot for c in counts), reverse=True)


def simulate(skew, n_experts, top_k, rows=1024, layers=2, seed=0):
    """Sorted expert shares of the bench's router at MUSE_PP_ROUTE_SKEW=skew: sigmoid of
    N(0, 0.7) scores plus a per-expert N(0, skew) bias, top_k per row."""
    rng = random.Random(seed)
    acc = [0.0] * n_experts
    for _ in range(layers):
        bias = [skew * rng.gauss(0, 1) for _ in range(n_experts)]
        cnt = [0] * n_experts
        for _ in range(rows):
            v = [1 / (1 + math.exp(-0.7 * rng.gauss(0, 1))) + bias[e] for e in range(n_experts)]
            for e in heapq.nlargest(top_k, range(n_experts), key=v.__getitem__):
                cnt[e] += 1
        for i, s in enumerate(shares(cnt)):
            acc[i] += s / layers
    return acc


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit(__doc__)
    tp = int(sys.argv[sys.argv.index("--tp") + 1]) if "--tp" in sys.argv else 8
    data, bad = read(args[0])
    if not data:
        sys.exit("no ROUTEHIST lines found")
    n_e = len(next(iter(data.values()))[0][2])
    top_k = 8
    contig = [e * tp // n_e for e in range(n_e)]
    sims = {}
    if "--no-fit" not in sys.argv:
        sims = {s: simulate(s, n_e, top_k) for s in SKEWS}

    def fit(counts):
        if not sims:
            return float("nan")
        sh = shares(counts)
        return min(sims, key=lambda s: sum(abs(a - b) for a, b in zip(sh, sims[s])))

    n_batches = max(len(v) for v in data.values())
    lives = [x[1] for x in next(iter(data.values()))]
    print(
        f"{args[0]}: {len(data)} layers, {n_batches} logged batches, {n_e} experts, tp {tp}, "
        f"live rows mean {sum(lives) / len(lives):.0f}, lines failing the sum check: {bad}"
    )
    print(
        "layer   eff  hot/mean  contig(pooled) snake(pooled)  contig/batch mean p90   "
        "snake/batch mean p90   skew"
    )
    rows = []
    for layer in sorted(data):
        pooled = [0] * n_e
        for _, _, c in data[layer]:
            for e, x in enumerate(c):
                pooled[e] += x
        place = snake_place(pooled, tp)
        cb = [rank_ratio(c, contig, tp) for _, _, c in data[layer] if sum(c)]
        sb = [rank_ratio(c, place, tp) for _, _, c in data[layer] if sum(c)]
        r = (
            eff(pooled),
            hot(pooled),
            rank_ratio(pooled, contig, tp),
            rank_ratio(pooled, place, tp),
            sum(cb) / len(cb),
            pct(cb, 0.9),
            sum(sb) / len(sb),
            pct(sb, 0.9),
            fit(pooled),
        )
        rows.append(r)
        print(
            f"{layer:5d} {r[0]:5.0f} {r[1]:8.1f} {r[2]:14.2f} {r[3]:13.2f} "
            f"{r[4]:17.2f} {r[5]:4.2f} {r[6]:16.2f} {r[7]:4.2f} {r[8]:6}"
        )
    m = [sum(r[i] for r in rows) / len(rows) for i in range(8)]
    sk = sorted(r[8] for r in rows)
    print(
        f"  all {m[0]:5.0f} {m[1]:8.1f} {m[2]:14.2f} {m[3]:13.2f} {m[4]:17.2f} {m[5]:4.2f} "
        f"{m[6]:16.2f} {m[7]:4.2f} {sk[len(sk) // 2]:6} (median)"
    )
    worst = max(rows, key=lambda r: r[4])
    print(
        f"worst layer by contiguous per-batch load: max/mean {worst[4]:.2f} "
        f"(snake {worst[6]:.2f}); layers with contiguous max/mean above 1.2: "
        f"{sum(1 for r in rows if r[4] > 1.2)} of {len(rows)}"
    )


if __name__ == "__main__":
    main()
