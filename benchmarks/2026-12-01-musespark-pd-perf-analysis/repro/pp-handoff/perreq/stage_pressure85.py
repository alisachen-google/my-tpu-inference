"""Summarize store pressure using only the PP0 and D TP0 event logs.

The potential window shortfall is a length bound. A usable SWA checkpoint also
has to arrive, pass validation, and fit the prefill-side admission budget.
"""

import gzip
import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path

from kvcauses import BASE
from storesize import PAGE, fields, sec, trace_lines


def combine(admitted, offers, start, end):
    out = Counter()
    for r, (t, p, h) in admitted.items():
        if not start <= t < end:
            continue
        stored, resume, landing = offers.get(r, (0, 0, 0))
        assert 0 <= resume <= stored and 0 <= h <= p
        short = max(0, min(stored * PAGE, p) - max(h, resume * PAGE))
        out.update(
            req=1,
            prompt=p,
            new=p - h,
            complete=r in offers,
            held=stored > 0,
            has_resume=resume > 0,
            pending=landing > 0,
            no_resume=resume == 0 and stored > 0,
            window_bound=short,
            window_cases=short >= PAGE,
            substantial=short >= 2048,
        )
    return out


def samples(stem, start, end):
    rows = []
    with gzip.open(stem, "rt", errors="ignore") as f:
        for line in f:
            if " TP0 " not in line[:40] or "[dram-offload] stage landing " not in line:
                continue
            t = sec(line[12:20])
            data = fields(line)
            if start <= t < end and "windows" in data and "used_pages" in data:
                rows.append(
                    (
                        t,
                        int(data["used_pages"]) / int(data["pages"]),
                        int(data["used_windows"]) / int(data["windows"]),
                    )
                )
    return rows


def read(n):
    f = Path(os.environ.get("H", BASE)) / "stall" / (n + ".collect.txt")
    h = f.read_text().split()
    a, b = sec(h[2]), sec(h[4])
    assert a < b
    d = str(Path(BASE) / "stall" / n)
    ads = {}
    for t, k, x in trace_lines(d + ".prefill.gz", "PP0"):
        if k == "admit":
            ads.setdefault(
                x["room"], (t, int(x["prompt"]), int(x["device"]) + int(x["host"]))
            )
    samples_all = []
    pushes = Counter()
    unique = {}
    duplicates = set()
    for i in range(int(os.environ.get("DECODERS", "2"))):
        role = "decode" + (str(i + 1) if i else "")
        fn = d + "." + role + ".gz"
        samples_all.extend(samples(fn, a, b))
        for t, k, x in trace_lines(fn, "TP0"):
            if k == "store_offer" and "landing_pages" in x:
                room = x["room"]
                if room in unique:
                    duplicates.add(room)
                unique[room] = tuple(
                    map(
                        int,
                        [x["stored_pages"], x["resumable_pages"], x["landing_pages"]],
                    )
                )
            if k == "store_push" and a <= t < b and x["result"] == "stored":
                if x.get("reason") == "already_held":
                    pushes["already_held"] += 1
                    continue
                pushes.update(
                    landed=1,
                    full=int(x["used_pages"]) >= 0.95 * int(x["capacity_pages"]),
                    evicted=x.get("evicted", "-") != "-",
                    new_pages=int(x["new_pages"]),
                    shared=int(x["reused_pages"]),
                )
    for key in duplicates:
        unique.pop(key, None)
    out = combine(ads, unique, a, b)
    quarters = [
        combine(ads, unique, a + i * 900, min(a + (i + 1) * 900, b) if i < 3 else b)
        for i in range(4)
    ]

    def fraction(seq):
        return round(statistics.mean(seq), 4)

    def detail(rows):
        return dict(
            n=len(rows),
            pages95=fraction(p >= 0.95 for _, p, _ in rows),
            windows95=fraction(w >= 0.95 for _, _, w in rows),
            pages=fraction(p for _, p, _ in rows),
            windows=fraction(w for _, _, w in rows),
        )

    return dict(
        name=n,
        unique=len(unique),
        ambiguous=len(duplicates),
        **out,
        **pushes,
        all=detail(samples_all),
        last=detail([x for x in samples_all if x[0] >= a + 2700]),
        quarter_new=[q["new"] for q in quarters],
        quarter_bound=[q["window_bound"] for q in quarters],
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        print(json.dumps(read(name)), flush=True)
