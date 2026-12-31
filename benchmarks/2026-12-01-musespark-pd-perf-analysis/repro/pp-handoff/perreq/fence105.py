"""Report only fully covered, steady KV fence counter windows.

Accept either raw or extracted text log lines. A per-rank CPU wait can
overlap other work. Never add waits from different ranks as wall time.
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

RX = re.compile(
    r"\[\d{4}-\d\d-\d\d (\d+):(\d+):(\d+) (PP|TP)(\d+) [^\]]+\] KV free fence over (\d+)s: .*?non-forward pool allocations (\d+), device syncs (\d+) \([.\d]+ per allocation, ([.\d]+) ms\), longest ([.\d]+) ms;"
)


def count(lines, lo, hi):
    per = defaultdict(list)
    for line in lines:
        if "KV free fence over" not in line:
            continue
        k = RX.search(line)
        assert k
        h, m, s = map(int, k.group(1, 2, 3))
        end = h * 3600 + m * 60 + s
        rank, period, n, c = map(int, k.group(5, 6, 7, 8))
        if period != 60 or end - period - 1 < lo or end + 1 > hi:
            continue
        ms, largest = map(float, k.group(9, 10))
        per[rank].append([end, n, c, ms, largest])
    assert set(per) == set(range(8))
    rows = []
    for r, v in sorted(per.items()):
        y = np.array(sorted(v))
        assert min(np.diff(y[:, 0])) >= 59
        rows.append(
            [r, len(y), y[:, 1].sum(), y[:, 2].sum(), y[:, 3].sum(), y[:, 4].max()]
        )
    return np.asarray(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("clocks", type=Path)
    p.add_argument("files", nargs="+", type=Path)
    args = p.parse_args()
    for f in args.files:
        rows = np.load(args.clocks / (f.name.split(".")[0] + ".69.npz"))["rows"]
        with f.open() as stream:
            lo = rows[:, 0].min()
            y = count(stream, lo, min(lo + 3600, rows[:, 2].max()))
        print(
            f.name.split(".fence")[0],
            *[
                np.percentile(y[:, i], [0, 50, 100]).round(2).tolist()
                for i in (1, 2, 3, 4, 5)
            ],
        )
