"""Independent high-water and release counts from periodic D store telemetry."""

import csv
import re
import sys
from datetime import datetime, timezone
from pathlib import Path


def counters(path):
    latest = {}
    rows = []
    for line in path.open(errors="replace"):
        if " TP0 " not in line or "] stage landing " not in line:
            continue
        z = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
        if "windows" not in z:
            continue
        t = datetime.fromisoformat(line[1:20]).replace(tzinfo=timezone.utc).timestamp()
        for k in (
            "superseded_windows",
            "evicted_windows",
            "evicted_pages",
            "landed",
            "resumed_at_spare",
            "miss_no_window",
        ):
            assert z.get(k, 0) >= latest.get(k, 0)
            latest[k] = z.get(k, 0)
        assert z["windows"] >= z.get("used_windows", 0)
        rows.append((t, z))
    assert rows
    return rows


def measure(name, side):
    p = Path("stall", name + "." + side + ".live.txt")
    sample = counters(p)
    t, z = sample[-1]
    assert all(
        (r["pages"], r["windows"]) == (z["pages"], z["windows"]) for _, r in sample
    )
    return dict(
        run=name,
        side=side,
        samples=len(sample),
        tight=sum(r["windows"] - r.get("used_windows", 0) <= 1 for _, r in sample),
        **{
            k: z.get(k, 0)
            for k in (
                "pages",
                "windows",
                "landed",
                "superseded_windows",
                "evicted_windows",
                "evicted_pages",
                "resumed_at_spare",
                "miss_no_window",
            )
        },
    )


if __name__ == "__main__":
    w = None
    for n in sys.argv[1:]:
        for d in ("d", "d2"):
            r = measure(n, d)
            if not w:
                w = csv.DictWriter(sys.stdout, fieldnames=list(r), lineterminator="\n")
                w.writeheader()
            w.writerow(r)
