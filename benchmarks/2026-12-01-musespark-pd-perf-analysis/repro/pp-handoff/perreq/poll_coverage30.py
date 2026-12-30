"""Count opportunities in TP0 queue samples during the scored time window.

Pass the stem of each job and the directory of filtered .decode*.dlogs records.
Snapshots do not include actual collective timing or empty scheduler iterations.
"""

import argparse
import datetime as dt
import json
import re
from pathlib import Path

RX = re.compile(
    r"(\d\d):(\d\d):(\d\d).*?Decode batch, #running-req: (\d+).*?"
    r"#prealloc-req: (\d+), #transfer-req: (\d+), #retracted-req: (\d+)"
)


def read(stall, directory, job):
    meta = json.loads((stall / (job + ".digest.json")).read_text())
    start = dt.datetime.fromisoformat(meta["time"])
    offset = start.hour * 3600 + start.minute * 60 + start.second
    for file in sorted(directory.glob(job + ".decode*.dlogs")):
        with file.open(errors="ignore") as src:
            for line in src:
                if " TP0 " not in line or "Decode batch" not in line:
                    continue
                match = RX.search(line)
                if not match:
                    continue
                h, m, s, bs, wait, live, retracted = map(int, match.groups())
                if (3600 * h + 60 * m + s - offset) % 86400 < int(meta["secs"]):
                    yield bs, wait, live, retracted


def summary(rows):
    cases = [(p, t) for _, p, t, rt in rows if not rt]
    counts = [x for pair in cases for x in pair if x]
    if not counts:
        return {}
    return dict(
        samples=len(rows),
        no_retractions=len(cases),
        both=sum(bool(p and t) for p, t in cases),
        nonempty=len(counts),
        fit=[(n, sum(x <= n for x in counts)) for n in (16, 24, 28, 40)],
        max_len=max(counts),
        fewer_pct=round(50 * sum(x <= 24 for x in counts) / len(counts), 3),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stall", type=Path, default=Path("stall"))
    p.add_argument("directory", type=Path)
    p.add_argument("jobs", nargs="+")
    args = p.parse_args()
    for job in args.jobs:
        rows = list(read(args.stall, args.directory, job))
        for ceiling in (3, 1000):
            print(
                job, ceiling, json.dumps(summary([r for r in rows if r[0] <= ceiling]))
            )
