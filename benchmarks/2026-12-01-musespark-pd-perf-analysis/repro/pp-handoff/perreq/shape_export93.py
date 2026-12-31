"""Export anonymous request shapes with reported D FULL holds for CPU replay.

From perreq and stall, use the router join in reload53. Absence of a
nonempty hold record is an estimated zero. Reject rows whose page totals
or window boundary disagree. Never write prompt contents or routing IDs.
"""

from pathlib import Path
import argparse
import json
from collections import Counter
import numpy as np
from reload53 import analyze


def shapes(n, scratch, events, page, window):
    _, client, records, mapping = analyze(n, scratch, events)
    seen = set()
    total = Counter()
    rows = []
    with client.open() as f:
        for line in f:
            obj = json.loads(line)
            d = obj["metadata"]
            if d["benchmark_phase"] != "profiling" or d.get("was_cancelled"):
                continue
            total["profiled"] += 1
            route = mapping.get(d["request_start_ns"] / 1e9)
            if not route:
                total["unmapped"] += 1
                continue
            room = str(route["room"])
            if room in seen:
                raise ValueError("ambiguous room")
            seen.add(room)

            def metric(k, obj=obj):
                return int((obj["metrics"].get(k) or {}).get("value") or 0)

            p = metric("usage_prompt_tokens") or metric("input_sequence_length")
            o = metric("output_sequence_length")
            if p <= 0 or o <= 0:
                total["empty"] += 1
                continue
            h = 0
            if room in records:
                _, _, h, pages = records[room]
                if not p <= h + page * pages < p + page:
                    total["bad_size"] += 1
                    continue
            end = max(0, p - window) // page * page
            if h > end or h % page:
                total["past_window"] += 1
                continue
            total["held"] += int(h > 0)
            total["cap"] += int(0 < h == end)
            rows.append([p, o, h])
    return total, np.asarray(rows, dtype=np.int64)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scratch", type=Path)
    p.add_argument("events", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--page", type=int, default=256)
    p.add_argument("--window", type=int, default=2047)
    p.add_argument("--sample", type=int, default=256)
    p.add_argument("--seed", type=int, default=3193)
    a = p.parse_args()
    for i, n in enumerate(a.names):
        counts, rows = shapes(n, a.scratch, a.events, a.page, a.window)
        ids = np.random.default_rng(a.seed + i).choice(
            len(rows), size=a.sample, replace=False
        )
        sample = rows[ids]
        print(
            n,
            len(rows),
            dict(counts),
            "population mean",
            rows.mean(0).round(1).tolist(),
            "sample mean",
            sample.mean(0).round(1).tolist(),
            "range",
            sample.min(0).tolist(),
            sample.max(0).tolist(),
            flush=True,
        )
        np.save(a.out / (n + ".shapes93.npy"), sample)
