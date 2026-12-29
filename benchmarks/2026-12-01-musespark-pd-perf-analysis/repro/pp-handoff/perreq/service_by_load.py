"""Break down P service by client-visible output streams.

Run from the benchmark directory with ijson installed. Give the run name
and the aggregate decode cap. For example, a 1P2D wave with 14 slots per
decoder takes 28. Inputs match perfetto_queue.py. Rows are complete timed
client turns. A stream lasts from first token until client completion.
The queue is sampled only at batch formation. Work includes canceled
turns on the server. Use these associations to locate stalls. They do not
identify which phase caused a particular request to wait.
"""

import argparse
from bisect import bisect_right
from collections import defaultdict
from math import ceil, floor
from statistics import fmean

from perfetto_queue import batches, forward_seconds
from target_mix import extract


def summarize(rows, cap, start, end, pf, util):
    # Use seconds after startup and before drain. Keep the same interior
    # interval for the nominal hour even when a client finishes late.
    times = range(start + 180, min(end - 30, start + 3600))
    if not times or cap <= 0:
        raise ValueError("Need a positive cap and more than 210 s of data")
    seconds = defaultdict(lambda: [0.0] * 5)

    def interval(index, u, v):
        for t in range(floor(u), ceil(v)):
            seconds[t][index] += max(0, min(t + 1, v) - max(t, u))

    for row in rows.values():
        first = row.start + row.ttft
        interval(0, row.start, first)
        interval(1, first, row.end)
        if row.new > 65536:
            interval(2, row.start, first)
        seconds[floor(first)][3] += 1
        seconds[floor(row.start)][4] += 1
    cut = [cap * x for x in (0.33, 0.55, 0.77)]
    bands = defaultdict(list)
    for t in times:
        waiting, active, large, first, arrival = seconds[t]
        entries = pf.get(t, [])
        q = fmean(e[0] for e in entries) if entries else 0
        row = (
            waiting,
            active,
            large,
            first,
            arrival,
            100 * util.get(t, 0),
            len(entries),
            bool(entries),
            q,
            sum(e[2] for e in entries) / 1000,
            sum(e[3] for e in entries) / 1000,
        )
        bands[bisect_right(cut, active) + 1].append(row)
        bands[0].append(row)
    print(
        "stream_min s waiting streaming large_waiting first/s arrivals/s P_fwd_pct batches/s present queue new_k/s host_k/s"
    )
    for i, items in sorted(bands.items()):
        low = "all" if not i else round(([0] + cut)[i - 1], 3)
        print(low, len(items), *[round(fmean(x), 3) for x in zip(*items)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("decode_cap", type=int)
    args = parser.parse_args()
    rows, excluded = extract("perreq/" + args.name + ".jsonl")
    a = floor(min(z.start for z in rows.values()))
    b = ceil(max(z.end for z in rows.values()))
    print(args.name, len(rows), "client turns", excluded)
    summarize(
        rows,
        args.decode_cap,
        a,
        b,
        batches(args.name, a, b),
        forward_seconds(args.name, a, b),
    )
