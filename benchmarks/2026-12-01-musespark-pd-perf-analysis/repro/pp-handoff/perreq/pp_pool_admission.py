"""Count successful MiniLB waits before and inside an AgentX profile.

The record is emitted on successful selection, so use that timestamp. It
cannot describe unsuccessful attempts, waits crossing a truncation point
or requests dropped before a decision. Match the log to its profile first.
"""

import argparse
import csv
import re
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from pp_busy_ranks import edges

WAIT = re.compile(r"admitted after prefill queue wait ([0-9.]+) s")
STAMP = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3})")


def waits(name, router):
    lo, hi = edges(name)
    intervals = {"before": [], "measured": [], "after": []}
    with router.open() as source:
        for line in source:
            m = WAIT.search(line)
            if m is None:
                continue
            ts = datetime.strptime(STAMP.search(line)[1], "%Y-%m-%d %H:%M:%S,%f")
            stamp = round(ts.replace(tzinfo=timezone.utc).timestamp() * 1e6)
            group = "before" if stamp < lo else "measured" if stamp < hi else "after"
            intervals[group].append(float(m[1]))
    for group, t in intervals.items():
        yield dict(
            name=name,
            group=group,
            admitted_after_wait=len(t),
            min_s=min(t, default=None),
            mean_s=round(mean(t), 6) if t else None,
            max_s=max(t, default=None),
        )


if __name__ == "__main__":
    x = argparse.ArgumentParser(description=__doc__)
    x.add_argument("out", type=Path)
    x.add_argument("names", nargs="+")
    a = x.parse_args()
    with a.out.open("w") as f:
        w = None
        for name in a.names:
            (router,) = Path("logs499", name).rglob("router.log")
            for row in waits(name, router):
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    w.writeheader()
                w.writerow(row)
