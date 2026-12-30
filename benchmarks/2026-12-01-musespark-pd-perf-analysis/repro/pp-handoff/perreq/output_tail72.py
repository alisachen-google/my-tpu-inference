"""Estimate which completed FULL pages might be worth retaining on D.

Keep admission times, locked path and in-flight allocations fixed. Reuse is
modeled only for prompt pages shared in the source block index. The suffix
is deliberately private, including any mixed last prompt page, so dropping
it receives no miss penalty. Compare both plausible commit boundaries. This
is a sensitivity check, not evidence that output pages can safely be dropped.
"""

from collections import Counter
from pathlib import Path
import argparse
import json
from tree66 import Cache, CAP, PAGE
from lrumodel29 import WINDOW


def client_lengths(f):
    lengths = {}
    with f.open() as stream:
        for line in stream:
            obj = json.loads(line)
            d = obj["metadata"]
            if d["benchmark_phase"] != "profiling" or d.get("was_cancelled"):
                continue
            start = d["request_start_ns"] / 1e9 * 1e6
            end = d["request_end_ns"] / 1e9 * 1e6

            def val(k):
                return (obj["metrics"].get(k) or {}).get("value") or 0

            prompt = int(val("usage_prompt_tokens") or val("input_sequence_length"))
            out = int(val("output_sequence_length"))
            if start in lengths or prompt < 1 or out < 1 or end < start:
                raise ValueError("invalid or nonunique client record")
            lengths[start] = (end, prompt, out)
    return lengths


def bounds(p, o):
    pure_input = p // PAGE
    mixed_end = (p + PAGE - 1) // PAGE
    low = (p + o - 1) // PAGE
    high = (p + o) // PAGE
    return pure_input, mixed_end, low, high


def extend(group, lengths):
    sizes, records = group
    sizes = list(sizes)
    expanded = []
    seen = set()
    tails = set()
    for client, start, end, limit, total, prompt, actual, path in records:
        observed, p, o = lengths.pop(client)
        a, b, lo, hi = bounds(p, o)
        if (
            observed != end
            or not client <= start <= end
            or total != b
            or limit > prompt
            or sum(sizes[t] for t in path[:limit]) != max(0, (p - WINDOW) // PAGE)
            or sum(sizes[t] for t in path[:prompt]) != a
            or sum(sizes[t] for t in path) != max(a, (p + o - 2 + PAGE) // PAGE)
        ):
            raise ValueError("inconsistent request or page alignment")
        tail = set(path[prompt:])
        if tail & seen or tails.intersection(path) or len(set(path)) != len(path):
            raise ValueError("replay models reusable generated pages")
        seen.update(path)
        tails.update(tail)
        # Give each private page a separate segment so that any end is representable.
        extra = sum(sizes[t] for t in path[prompt:])
        suffix = list(range(len(sizes), len(sizes) + extra))
        sizes.extend([1] * extra)
        if a + extra < hi:
            raise ValueError("committed tail exceeds the reserved storage")
        expanded.append(
            (
                start,
                end,
                limit,
                total,
                prompt,
                actual,
                path[:prompt] + suffix,
                (a, b, lo, hi),
            )
        )
    return sizes, expanded


def replay(data, cap, policy, verify=False, *, factory=Cache):
    sizes, records = data
    c = factory(sizes, cap // PAGE)
    stats = c.stats
    if policy not in ("plus", "minus", "prompt", "mixed", "reserved"):
        raise ValueError("unknown policy")
    events = []
    for i, (start, end, *_) in enumerate(records):
        events.extend(((start, 0, i), (end, 1, i)))
    active = {}
    for now, finished, i in sorted(events):
        start, end, limit, total, prompt, actual, path, (a, b, lo, hi) = records[i]
        if not finished:
            node, alloc, held = c.admit(path, limit)
            active[i] = (node, alloc)
            if not 0 <= held <= a:
                raise ValueError("impossible hold")
            stats.update(
                requests=1,
                incoming=total - held,
                actual=actual,
                abs_err=abs(total - held - actual),
                large=int(total - held >= 256),
                held=held,
                full_prompt=a,
                mixed=int(b > a and lo >= b),
                pure_d=max(0, lo - b),
                pure_d_hi=max(0, hi - b),
                output_reqs=int(lo > b),
                boundary=int(hi > lo),
                mixed_hi=int(b > a and hi >= b),
            )
        else:
            stop = {
                "plus": prompt + hi - a,
                "minus": prompt + lo - a,
                "prompt": prompt,
                "mixed": prompt + min(lo, b) - a,
                "reserved": len(path),
            }[policy]
            c.release(path, stop, *active.pop(i))
        if c.memory > c.cap:
            c.trim({})
        if verify:
            c.validate(active)
    if active:
        raise ValueError("unreleased active records")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index", type=Path, help="Private segment66 compact index")
    ap.add_argument("client", type=Path, help="Original client JSONL")
    ap.add_argument("--capacity", type=int, nargs="+", default=[CAP])
    args = ap.parse_args()
    lengths = client_lengths(args.client)
    data = [extend(g, lengths) for g in json.loads(args.index.read_bytes())]
    for cap in args.capacity:
        result = {}
        for method in ("reserved", "minus", "plus", "mixed", "prompt"):
            r = Counter()
            for g in data:
                r.update(replay(g, cap, method))
            result[method] = r
        d = result["minus"]
        print(
            json.dumps(
                dict(
                    cap=cap,
                    unmatched=len(lengths),
                    **d,
                    feasible=not any(r["overcommit"] for r in result.values()),
                    pressure={k: r["overcommit"] for k, r in result.items()},
                    pages={k: r["incoming"] for k, r in result.items()},
                    big={k: r["large"] for k, r in result.items()},
                    delta={
                        k: round(100 * (r["incoming"] / d["incoming"] - 1), 3)
                        for k, r in result.items()
                    },
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
