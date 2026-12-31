"""Replay alternative *first* decode placements, preserving original spill decisions.

Carry a changed pin only over unambiguous sticky visits. Use fixed client
intervals. Excess active streams in this replay measure work that would
need to be shifted in time. The trace cannot predict new request lengths
or serving rates. Run from a private benchmark collection with two decoders.
Token skew and context outputs are in billions of token-seconds. A slow
stream is one in the original slow decile. Each slow stream is charged its
decoder's original active context, including itself, after placement changes.
"""

import argparse
import heapq
import json
from pathlib import Path

from target_mix import extract, p90
from turn_eviction import routes


def pairs(name, folder):
    profile = Path("perreq", name + ".jsonl")
    t, omit = extract(profile)
    meta = json.loads(Path("stall", name + ".digest.json").read_text())
    assert not omit and len(t) == meta["good"] and not meta["output_error"]
    limit = p90(list(t.values()))
    assert abs(limit - meta["p90"]) < 0.011
    (log,) = (folder / name).glob("**/router.log")
    d = routes(profile, log)
    urls = sorted({a["decision"] for a in d.values() if a})
    assert len(urls) == 2
    result = []
    for v in sorted(t.values()):
        r = d.get(v.start)
        if not r:
            continue
        scores = dict(r["sampled_references"])
        dst = urls.index(r["decision"])
        gap = (
            (scores[urls[1 - dst]] - scores[urls[dst]])
            if set(scores) == set(urls)
            else None
        )
        if gap is not None and r["policy"] == "fallback_no_affinity":
            assert gap >= 0
        result.append((v, r["key"], r["policy"], dst, gap, 0 < v.rate <= limit))
    return result, len(t) - len(result)


def replay(rows, rule, cap, scale=1.0):
    """Use the actual sampled score gap at the initial placement.

    The count-only and mixed scores try 64 Ki and 16 Ki token-equivalents
    per additional request. The severe case uses the default resident-load
    spill delta of 500k tokens. These examples affect replay only.
    """
    if not rows or scale < 0 or cap < 1:
        raise ValueError("need nonempty placements, positive cap and nonnegative scale")
    end, changes, client = [], {}, []
    count, work = [0, 0], [0, 0]
    now = rows[0][0].start
    total, skew, swaps, flips = 0, 0, 0, 0
    for t, key, policy, dst, gap, slow in rows:
        before, prev = changes.get(key, (dst, dst))
        chosen = dst
        while end and end[0][0] <= t.start:
            ts, d, amount = heapq.heappop(end)
            skew += (ts - now) * abs(work[0] - work[1])
            now = ts
            count[d] -= 1
            work[d] -= amount
        skew += (t.start - now) * abs(work[0] - work[1])
        now = t.start
        peer = 1 - dst
        req = count[dst] - count[peer]
        tokens = (work[dst] - work[peer]) * scale
        live_diff = tokens + 16384 * req
        if policy == "sticky" and before == dst:
            chosen = prev
        elif policy == "fallback_no_affinity" and gap is not None:
            total += 1
            if (
                rule == "count"
                and req * 65536 > gap
                or rule == "excess"
                and live_diff > gap
                or rule == "both"
                and req > 0
                and tokens > gap
                or rule == "dominates"
                and req > 0
                and tokens > 0
                or rule == "severe"
                and req > 0
                and tokens > gap
                and gap < 500000 < tokens
            ):
                chosen = peer
                swaps += 1
        changes[key] = dst, chosen
        if dst != chosen:
            flips += 1
        count[chosen] += 1
        work[chosen] += t.prompt
        heapq.heappush(end, (t.end, chosen, t.prompt))
        client.append((t.start + t.ttft, 1, chosen, t.prompt, int(slow)))
        client.append((t.end, -1, chosen, -t.prompt, -int(slow)))
    while end:
        ts, d, amount = heapq.heappop(end)
        skew += (ts - now) * abs(work[0] - work[1])
        now = ts
        work[d] -= amount
    active, ctx, tail = [0, 0], [0, 0], [0, 0]
    excess = load = slow_context = 0
    last = min(row[0] for row in client)
    for at, k, d, tokens, p in sorted(client):
        duration = at - last
        excess += duration * sum(max(0, x - cap) for x in active)
        load += duration * abs(ctx[0] - ctx[1])
        slow_context += duration * sum(x * y for x, y in zip(tail, ctx))
        active[d] += k
        ctx[d] += tokens
        tail[d] += p
        last = at
    assert not any(active + ctx + tail + work)
    return [
        total,
        swaps,
        flips,
        round(skew / 1e9, 4),
        round(load / 1e9, 4),
        round(excess, 2),
        round(slow_context / 1e9, 4),
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("archive", type=Path)
    cli.add_argument("jobs", nargs="+")
    cli.add_argument("--cap", type=int, required=True)
    cli.add_argument("--scale", type=float, default=1.0)
    args = cli.parse_args()
    print(
        "job matched omitted rule cold changed_cold changed_total lifetime_skew active_skew excess_stream_s slow_context"
    )
    for n in args.jobs:
        x, omitted = pairs(n, args.archive)
        for k in ("original", "count", "excess", "both", "dominates", "severe"):
            print(
                n, len(x), omitted, k, *replay(x, k, args.cap, args.scale), flush=True
            )
