"""Historical locked page pressure under alternative pool sizes.

Compare rounded observations to both sides of each proposed capacity.
This screen cannot replay new queues or establish device feasibility.
"""

import csv
import gzip
import re
import sys
from pathlib import Path

from pp_cache_wait import seconds


def samples(name):
    start, end = map(
        seconds,
        re.search(
            r"timed window (\d\d:\d\d:\d\d) to (\d\d:\d\d:\d\d)",
            Path("stall", name + ".collect.txt").read_text(),
        ).groups(),
    )
    timespan = (end - start) % 86400
    pat = re.compile(
        rb"^\[20[0-9-]+ (\d\d:\d\d:\d\d) PP0 PID\d+\] Prefill batch, .*?full token usage: ([.\d]+), window_\d+ token usage: ([.\d]+), .*?#queue-req: (\d+), .*?#inflight-req: (\d+)"
    )
    with gzip.open(Path("stall", name + ".prefill.gz"), "rb") as stream:
        for line in stream:
            if b" PP0 " not in line or b"Prefill batch, " not in line:
                continue
            m = pat.match(line)
            if not m:
                continue
            t, f, w, q, r = m.groups()
            if (seconds(t.decode()) - start) % 86400 <= timespan:
                yield round(float(f) * 100), round(float(w) * 100), int(q), int(r)


def describe(name, data, old_f, old_w):
    for key, ix in (("full", 0), ("swa", 1)):
        raw = sorted(row[ix] for row in data)
        high = raw[-1]
        old = (old_f, old_w)[ix]
        upper = min(old, (old * (2 * high + 1) + 199) // 200)
        lower = max(0, (old * (2 * high - 1)) // 200)
        yield dict(
            run=name,
            pool=key,
            n=len(data),
            cap=old,
            median=raw[len(raw) // 2],
            p90=raw[9 * len(raw) // 10],
            p99=raw[99 * len(raw) // 100],
            max=high,
            peak_low=lower,
            peak_high=upper,
            peak_free_low=old - upper,
            peak_free_high=old - lower,
            queued=sum(q > 0 for _, _, q, r in data),
            inflight=max(r for _, _, q, r in data),
        )


if __name__ == "__main__":
    w = None
    for name in sys.argv[1:]:
        points = list(samples(name))
        with gzip.open(Path("stall", name + ".prefill.gz"), "rb") as src:
            pools = {}
            for line in src:
                if b" PP0 " in line and b" KV Cache is allocated." in line:
                    m = re.search(
                        rb"(Full|SWA) KV Cache is allocated.*#tokens: (\d+)", line
                    )
                    if m:
                        pools.setdefault(m[1], int(m[2]))
                    if len(pools) == 2:
                        break
        for row in describe(name, points, pools[b"Full"], pools[b"SWA"]):
            if w is None:
                w = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                w.writeheader()
            w.writerow(row)
            sys.stdout.flush()
