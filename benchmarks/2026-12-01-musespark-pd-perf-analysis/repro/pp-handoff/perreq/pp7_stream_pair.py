"""Compare client-side buffering in two complete Exos profiles and
their common completion window. Keep the original rates for scoring.
"""

from pathlib import Path
import orjson
from stream_visibility68 import read, audit
import sys
import csv


def load(path):
    clocks = []
    with path.open("rb") as f:
        for row in f:
            meta = orjson.loads(row)["metadata"]
            if meta["benchmark_phase"] == "profiling" and not meta["was_cancelled"]:
                clocks.append((meta["request_start_ns"], meta["request_end_ns"]))
    data = list(read(path))
    assert len(data) == len(clocks)
    return min(x[0] for x in clocks), list(zip(clocks, data))


def window(paths):
    a, b = [load(p) for p in paths]
    start = max(a[0], b[0])
    stop = min(a[0], b[0]) + 3600 * 10**9
    assert stop - start > 3300 * 10**9
    for name, (_, entries) in zip(paths, (a, b)):
        for sample in ("full", "common"):
            data = [v for (_, e), v in entries if sample == "full" or start <= e < stop]
            stats = audit(data, 64, 50)
            low, high = stats.pop("all_short_assigned_extremes")
            yield dict(
                run=name.stem,
                sample=sample,
                common_seconds=round((stop - start) / 1e9, 3),
                **stats,
                low=low,
                high=high,
            )


if __name__ == "__main__":
    w = None
    assert len(sys.argv) % 2 == 1
    for i in range(1, len(sys.argv), 2):
        for r in window(list(map(Path, sys.argv[i : i + 2]))):
            if w is None:
                w = csv.DictWriter(sys.stdout, fieldnames=list(r), lineterminator="\n")
                w.writeheader()
            w.writerow(r)
