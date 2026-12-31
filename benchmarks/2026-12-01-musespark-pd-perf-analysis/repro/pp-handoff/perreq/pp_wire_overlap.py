"""Match the receiver to its upstream forward on single-host PP8.

Run ppstep_parse.py first. Expect the normalized FIFO log times (seconds of
day) and matching burst order on all ranks. Buckets are checked against the
rank zero batch log by counting back from the last forward. Times on the
same host are comparable, but include dispatch and callback latency. This is
an overlap breakdown, not an on-device interconnect bandwidth measurement.
No names, text, task IDs or token IDs are emitted.
"""

import argparse
import json
import re
from pathlib import Path

from ppstep_lib import load_runs, is_fwd

ORDER = ("0x0x0", "0x1x0", "1x1x0", "1x0x0")
TRACKS = tuple(f"{x}_TC{k}" for x in ORDER for k in range(2))


def cut(start, stop, edge):
    return max(0.0, min(stop, edge) - start)


def portions(incoming, ready, packed):
    """Split a blocking op by upstream forward end and send-buffer completion."""
    start, stop = incoming
    if start > stop or ready > packed:
        raise ValueError("unordered interval")
    compute = cut(start, stop, ready)
    before_send = cut(start, stop, packed)
    return compute, before_send - compute, stop - start - before_send


def intervals(runs, buckets, rank, parts):
    ix = [i for i, e in enumerate(runs) if is_fwd(e[-1])]
    if not buckets or len(ix) < len(buckets):
        raise ValueError(f"PP{rank} missing events")
    codes = [int(re.search(r"split(\d+)_fwd", runs[i][-1])[1]) for i in ix]
    lowest = min(codes)
    if [v - lowest + 1 for v in codes[-len(buckets) :]] != buckets:
        raise ValueError(f"PP{rank} batch shape mismatch")
    ix = ix[-len(buckets) :]
    grouped = []
    for j, i in enumerate(ix):
        f = runs[i]
        if f[1] < f[0] or f[2] < f[1] or (j and runs[ix[j - 1]][2] > f[1]):
            raise ValueError("non-monotonic clock or midnight wrap")
        if not j:
            grouped.append((f, [], []))
            continue
        m = [(s, t) for _, s, t, op in runs[ix[j - 1] + 1 : i] if op == "mul"]
        outgoing = parts if rank < len(TRACKS) - 1 else 0
        incoming = parts if rank else 0
        if len(m) == outgoing + incoming:
            if any(t < s for s, t in m) or any(x[1] > y[0] for x, y in zip(m, m[1:])):
                raise ValueError("overlapping multiply events")
            grouped[-1] = (*grouped[-1][:2], m[:outgoing])
            grouped.append((f, m[outgoing:], []))
        else:
            grouped.append((f, [], []))
    return grouped


def measure(sender, receiver, first, start, stop):
    values = []
    unknown = 0
    for (src, _, tx), (dst, rx, _), (base, _, _) in zip(
        sender, receiver, first, strict=True
    ):
        if not start <= base[0] < stop or dst[2] > stop:
            continue
        if not tx or not rx:
            unknown += 1
            continue
        if src[2] > tx[0][0] or rx[-1][-1] > dst[1]:
            raise ValueError("wrong event order")
        f, p, r = portions(rx[0], src[2], tx[-1][1])
        values.append(
            (
                f,
                p,
                r,
                sum(b - a for a, b in rx[1:]),
                sum(b - a for a, b in tx),
                dst[2] - dst[1],
                cut(*rx[0], src[1]),
                cut(*rx[0], src[0]),
                rx[0][1] - tx[-1][1],
            )
        )
    if not values:
        raise ValueError("no aligned events")
    fields = (
        "upstream_pending",
        "sender_preparation",
        "remaining",
        "later_rx",
        "send_ops",
        "forward",
        "before_upstream_start",
        "before_upstream_submission",
    )
    return {
        "n": len(values),
        "missing": unknown,
        "rx_before_tx_finished": sum(v[-1] < -1e-6 for v in values),
        "seconds": {
            name: round(sum(v[j] for v in values), 6) for j, name in enumerate(fields)
        },
    }


def inspect(prefix, start, stop, parts, granule=1024):
    if not 0 <= start < stop <= 86400 or granule <= 0 or parts < 1:
        raise ValueError("bad interval or configuration")
    runs = load_runs(str(prefix) + ".runs.tsv")
    by_rank = [[] for _ in TRACKS]
    with open(str(prefix) + ".batch.tsv") as stream:
        for line in stream:
            cols = line.split("\t")
            by_rank[int(cols[1])].append(int(cols[5]))
    if not by_rank[0] or any(x != by_rank[0] for x in by_rank):
        raise ValueError("unequal batch lists across ranks")
    buckets = [max(1, (n + granule - 1) // granule) for n in by_rank[0]]
    stages = [
        intervals(runs[track], buckets, i, parts) for i, track in enumerate(TRACKS)
    ]
    return {
        "checked_batches": len(buckets),
        "links": [
            measure(s, d, stages[0], start, stop) for s, d in zip(stages, stages[1:])
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", type=Path)
    p.add_argument("start", type=float)
    p.add_argument("stop", type=float)
    p.add_argument(
        "--parts", type=int, default=2, help="out-of-graph multiplies per endpoint"
    )
    p.add_argument("--granule", type=int, default=1024)
    print(json.dumps(inspect(**vars(p.parse_args()))))
