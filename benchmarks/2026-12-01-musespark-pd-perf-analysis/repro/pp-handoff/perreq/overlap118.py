"""Compare two AgentX profiles with prefill logs on shared UTC windows.

Run from the private work directory with perreq/NAME.jsonl and
stall/NAME.prefill.gz. Prints aggregate statistics only. Reconstructs the
logical hits of the prefill scheduler, which need not equal physical DMA.
"""

import argparse
import datetime as dt
import gzip
import math
import re
from pathlib import Path

import numpy as np
from target_mix import extract


def prefill(n):
    keys = [
        "#new-token",
        "#hbm-hit-token",
        "#host-hit-token",
        "#queue-req",
        "#bootstrap-req",
        "#inflight-req",
        "full token usage",
        "#pending-token",
        "window_2047 token usage",
        "#new-seq",
    ]
    rows = []
    with gzip.open(Path("stall", n + ".prefill.gz"), "rt", errors="replace") as f:
        for s in f:
            if "Prefill batch" not in s or not re.search(r" (?:PP|TP)0 ", s[:48]):
                continue
            t = dt.datetime.fromisoformat(s[1:20]).replace(tzinfo=dt.UTC).timestamp()
            v = dict(re.findall(r"([#\w\- ]+): ([0-9.]+)", s))
            v = {k.strip(): float(a) for k, a in v.items()}
            rows.append([t] + [v.get(k, np.nan) for k in keys])
    data = np.asarray(rows)
    if not len(data) or not np.isfinite(data[:, :4]).all():
        raise ValueError("Missing prefill token counters")
    return data


def accounting(rows, left, right, decoders, chips):
    complete = [r for r in rows if left < r.end <= right]
    seconds = right - left
    gen = sum(max(0, min(right, r.end) - max(left, r.start + r.ttft)) for r in rows)
    stream = gen / seconds / decoders
    out = sum(r.output for r in complete)
    tot = sum(r.total for r in complete)
    factors = np.array([stream, out / gen, tot / out])
    assert math.isclose(factors.prod() * decoders / chips, tot / seconds / chips)
    return np.array(
        [
            len(complete),
            tot / seconds / chips,
            out / seconds / chips,
            np.percentile([r.rate for r in complete if r.rate > 0], 10),
            np.mean([r.ttft for r in complete]),
            np.percentile([r.ttft for r in complete], 90),
            np.mean([r.prompt for r in complete]),
            np.mean([r.output for r in complete]),
            *factors,
        ]
    )


def report(args):
    turns = []
    batches = []
    for name in args.runs:
        v, miss = extract(Path("perreq", name + ".jsonl"))
        assert v and not miss
        turns.append(v)
        batches.append(prefill(name))
    start = max(min(v.start for v in data.values()) for data in turns)
    stop = min(max(v.end for v in data.values()) for data in turns)
    for trim in (0, 300):
        lo, hi = start + trim, stop - trim
        a, b = math.ceil(lo), math.floor(hi)
        assert b > a, "need a longer shared span"
        print(
            "UTC",
            dt.datetime.fromtimestamp(lo, dt.UTC),
            dt.datetime.fromtimestamp(hi, dt.UTC),
            round(hi - lo, 4),
        )
        print(
            "client: completions total/chip output/chip p90 mean_ttft p90_ttft prompt output active/D output/stream-second total/output"
        )
        stats = [
            accounting(d.values(), lo, hi, args.decoders, args.chips) for d in turns
        ]
        for name, stats_one in zip(args.runs, stats, strict=True):
            print(name, stats_one.round(5).tolist())
        print("second/first factors", (stats[1][-3:] / stats[0][-3:]).round(6).tolist())
        print(
            "scheduler: batches new/s HBM/s host/s HBM% combined% queue bootstrap xfer full pending swa sequences/batch new/batch"
        )
        for n, data in zip(args.runs, batches, strict=True):
            r = data[(a <= data[:, 0]) & (data[:, 0] < b)]
            assert len(r) and data[0, 0] <= a + 30 and data[-1, 0] >= b - 30
            tokens = r[:, 1:4].sum(axis=0)
            print(
                n,
                len(r),
                np.array(
                    [
                        *(tokens / (b - a)),
                        100 * tokens[1] / sum(tokens),
                        100 * sum(tokens[1:]) / sum(tokens),
                        *r[:, 4:].mean(axis=0),
                        tokens[0] / len(r),
                    ]
                )
                .round(4)
                .tolist(),
            )
        common = [
            k
            for k in sorted(set(turns[0]) & set(turns[1]))
            if all(lo <= v[k].start and v[k].end <= hi and v[k].rate > 0 for v in turns)
        ]
        equal = [
            k
            for k in common
            if turns[0][k].prompt == turns[1][k].prompt
            and turns[0][k].output == turns[1][k].output
        ]
        for lab, keys in (("same turn", common), ("equal lengths", equal)):
            print(lab, len(keys), "conversations", len({k[0] for k in keys}))
            if keys:
                for name, dd in zip(args.runs, turns, strict=True):
                    rr = [dd[k] for k in keys]
                    print(
                        name,
                        "prompt output new TTFT p90",
                        np.array(
                            [
                                np.mean([getattr(r, k) for r in rr])
                                for k in ["prompt", "output", "new", "ttft"]
                            ]
                            + [np.percentile([r.rate for r in rr], 10)]
                        )
                        .round(4)
                        .tolist(),
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs=2)
    p.add_argument("--decoders", type=int, default=2)
    p.add_argument("--chips", type=int, default=12)
    report(p.parse_args())
