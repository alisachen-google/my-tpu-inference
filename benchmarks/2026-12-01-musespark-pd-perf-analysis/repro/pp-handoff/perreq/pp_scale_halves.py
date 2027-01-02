"""Compare rollout halves on the same local phase clock, before drain.

Align TPU, server counters and client intervals to whole UTC seconds
inside each 600s half. Omit the boundary second when clocks are fractional.
Occupancy only covers completed requests with validated client spans.
"""

import argparse
import csv
import gzip
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from pp_busy_ranks import edges, parse, queue, series, union
from pp_pilot_windows import events, stats


def prefill(name, i, left, width):
    counts = np.zeros((width, 3), dtype=int)
    with gzip.open(
        Path("stall", name + ".prefill" + (str(i) if i else "") + ".gz")
    ) as f:
        for line in f:
            if b" PP0 " not in line[:48] or b"] Prefill batch, " not in line:
                continue
            dt = datetime.fromisoformat(line[1:20].decode()).replace(
                tzinfo=timezone.utc
            )
            offset = int(dt.timestamp()) - left
            if 0 <= offset < width:
                v = dict(re.findall(rb"#([\w-]+): (\d+)", line))
                assert int(v[b"cached-token"]) == int(v[b"hbm-hit-token"]) + int(
                    v[b"host-hit-token"]
                )
                counts[offset] += [
                    int(v[k])
                    for k in (b"new-token", b"hbm-hit-token", b"host-hit-token")
                ]
    if not counts.sum():
        raise ValueError("Missing prefill counters")
    return counts


def measure(name, p, d):
    data = events(Path("perreq", name + ".jsonl"))
    lo, hi = edges(name)
    raw, _ = parse(name, lo, hi, p)
    left = lo // 10**6
    width = hi // 10**6 + 1 - left
    assert len(raw) == (p + d) * 8 and width >= 1200
    busy = {"P": [], "D": []}
    for (role, rank), values in raw.items():
        x = np.concatenate(
            [np.frombuffer(a, dtype=np.int64).reshape(-1, 2) for a in values.values()]
        )
        busy[role[0]].append(series(union(x), lo % 10**6, width))
    q = np.array([queue(name, left, left + width - 1, i) for i in range(p)])
    counts = sum(prefill(name, i, left, width) for i in range(p))
    start = min(row[0] for row in data)
    for half in range(2):
        begin = start + half * 600 * 10**9
        a = (begin + 10**9 - 1) // 10**9
        b = (begin + 600 * 10**9) // 10**9
        span = slice(a - left, b - left)
        sec = b - a
        completed = [t for t in data if a * 10**9 <= t[1] < b * 10**9]
        streams = sum(
            max(0, min(t[1] / 1e9, b) - max(t[0] / 1e9 + t[4] / 1e3, a)) for t in data
        )
        local = q[:, span]
        seen = local.min(0) >= 0
        new, hbm, host = counts[span].sum(0)
        result = dict(
            name=name,
            half=half + 1,
            seconds=sec,
            observed=seen.sum(),
            hot=(seen & (local.sum(0) >= 5)).sum(),
            p_busy=100 * np.mean(np.array(busy["P"])[:, span]),
            d_busy=100 * np.mean(np.array(busy["D"])[:, span]),
            active_per_D=streams / d / sec,
            new=new,
            hbm=hbm,
            host=host,
            uncached_pct=100 * new / (new + hbm + host),
            mean_input=np.mean([t[2] for t in completed]),
            **stats(completed, sec, 4 * (p + d)),
        )
        yield {k: round(v, 6) if isinstance(v, float) else v for k, v in result.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    parser.add_argument("--prefills", type=int, default=1)
    parser.add_argument("--decodes", type=int, default=2)
    a = parser.parse_args()
    rows = list(measure(a.name, a.prefills, a.decodes))
    with a.out.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
