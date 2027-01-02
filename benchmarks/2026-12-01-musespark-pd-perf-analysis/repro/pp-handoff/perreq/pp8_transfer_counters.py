"""Read per-rank counters from CC66 engine exports. Use samples within the client window."""

import argparse
import csv
import datetime as dt
import gzip
import itertools
import math
import re
from collections import defaultdict

import numpy as np

NAMES = ("f29-pp66-4", "f29-pp66-3", "f29-pp66-8", "f29-spep66-8")
TIMERS = (
    "queue_time_seconds",
    "kv_transfer_alloc_ms",
    "kv_transfer_latency_ms",
    "kv_transfer_total_mb",
)
TIMER_FIELDS = {t + k for t in TIMERS for k in ("_sum", "_count")}


def series(n):
    values = defaultdict(dict)
    with gzip.open("stall/" + n + ".engine_metrics.txt.gz", "rt") as f:
        for raw in f:
            time, worker, field, y = raw.split()
            name = field.split("{")[0].removeprefix("sglang:")
            labels = dict(re.findall(r'(\w+)="([^"]*)"', field))
            if name in ("load_back_tokens_total", "hicache_backup_tokens_total"):
                name += "_" + labels["pool"]
            elif name not in TIMER_FIELDS:
                continue
            rank = max(int(labels["pp_rank"]), int(labels["tp_rank"]))
            key = (worker, name, rank)
            if int(time) in values[key] or not math.isfinite(float(y)) or float(y) < 0:
                raise ValueError((n, key, time))
            values[key][int(time)] = float(y)
    return values


def get(n, x, lo, hi, window):
    times = [
        set(d)
        for (w, k, r), d in x.items()
        if d
        and k
        in (
            "queue_time_seconds_count",
            "kv_transfer_alloc_ms_count",
            "kv_transfer_latency_ms_count",
        )
    ]
    if not times:
        raise ValueError("No time series")
    ends = sorted(t for t in set.intersection(*times) if lo <= t <= hi)
    if len(ends) < 2:
        raise ValueError("No common sampling window")
    first, last = ends[0], ends[-1]

    def delta(w, k, r):
        s = x.get((w, k, r))
        if not s:
            return None
        if first not in s or last not in s:
            raise ValueError((n, w, k, r, first, last, min(s), max(s)))
        a = [v for t, v in sorted(s.items()) if first <= t <= last]
        if min(np.diff(a)) < 0:
            raise ValueError("Counter reset")
        return a[-1] - a[0]

    def mean(w, k, r):
        count = delta(w, k + "_count", r)
        total = delta(w, k + "_sum", r)
        if count is None and total is None:
            return None
        if count is None or total is None or (count == 0 and total != 0):
            raise ValueError((w, k, r, "invalid count or sum"))
        return total / count if count > 0 else None

    rows = []
    for w in ("prefill0", "decode1", "decode2"):
        for r in range(8):
            raw = {
                "run": n,
                "window": window,
                "start": first,
                "end": last,
                "duration": last - first,
                "role": w,
                "rank": r,
            }
            for k in TIMERS:
                raw[k] = mean(w, k, r)
                if raw[k] is None and (
                    k == "queue_time_seconds"
                    or w == "prefill0"
                    or k == "kv_transfer_alloc_ms"
                ):
                    raise ValueError((w, k, r, "no observations"))
                raw[k + "_n"] = delta(w, k + "_count", r)
            for k in ("load_back_tokens_total", "hicache_backup_tokens_total"):
                for pool in ["kv", "swa"]:
                    raw[k + "_" + pool] = delta(w, k + "_" + pool, r)
            rows.append(raw)
    return rows


def summarize(n, rows):
    a = [i for i in rows if i["role"] == "prefill0"]
    b = [i for i in rows if i["role"] != "prefill0"]

    def average(z, k):
        if all(r[k] is None for r in z):
            return None
        if any(r[k] is None for r in z):
            raise ValueError(("partial coverage", k))
        if k in TIMERS:
            return round(
                np.average([r[k] for r in z], weights=[r[k + "_n"] for r in z]), 3
            )
        return round(sum(r[k] for r in z) / 8, 1)

    print(
        n,
        a[0]["window"],
        a[0]["duration"],
        a[0]["kv_transfer_latency_ms_n"],
        "P",
        *[average(a, k) for k in TIMERS],
        "D",
        *[average(b, k) for k in TIMERS[:2]],
        "reload",
        *[average(z, "load_back_tokens_total_kv") for z in (a, b)],
        "backup",
        average(a, "hicache_backup_tokens_total_kv"),
        flush=True,
    )


FIELDS = {
    "stage": (
        "push_started",
        "push_stored",
        "push_stored_tokens",
        "recall_offers",
        "recall_filtered_offers",
        "recall_pulls",
        "recall_pulled_pages",
        "recall_held",
        "recall_late",
        "recall_adopted_backup_tokens",
    ),
    "recall": (
        "offers",
        "filtered_offers",
        "pulls",
        "pulled_tokens",
        "pulled_swa_tokens",
        "skipped_local_host",
    ),
    "push": ("started", "stored"),
}


def recall(n, lo, hi):
    streams = defaultdict(list)
    tags = ("recall", "push") if n == NAMES[-1] else ("stage",)
    marker = b" TP0 " if n == NAMES[-1] else b" PP0 "
    with gzip.open("stall/" + n + ".prefill.gz", "rb") as f:
        for r in f:
            if b"[dram-offload]" not in r[:68] or marker not in r[:48]:
                continue
            t = int(
                dt.datetime.fromisoformat(r[1:20].decode())
                .replace(tzinfo=dt.UTC)
                .timestamp()
            )
            if not lo <= t < hi:
                continue
            vals = r.split(b"[dram-offload] ")[-1]
            label = vals.split()[0].decode()
            if label not in tags:
                continue
            entries = {
                k.decode(): int(v) for k, v in re.findall(rb"(\w+)=(\d+)(?:\s|$)", vals)
            }
            if entries:
                streams[label].append((t, entries))
    for label in tags:
        rows = streams[label]
        if (
            len(rows) < 2
            or rows[0][0] >= rows[-1][0]
            or any(t[0] > s[0] for t, s in itertools.pairwise(rows))
        ):
            raise ValueError((n, label, "missing or unordered samples"))
        for k in FIELDS[label]:
            # log_offload_stats omits counters whose value is zero.
            if k not in rows[-1][1]:
                raise ValueError((n, label, k, "unobserved counter"))
            values = [r[1].get(k, 0) for r in rows]
            if min(np.diff(values)) < 0:
                raise ValueError((n, label, k, "reset"))
            yield {
                "run": n,
                "source": label,
                "start": rows[0][0],
                "end": rows[-1][0],
                "samples": len(rows),
                "counter": k,
                "delta": values[-1] - values[0],
            }


def write(path, data):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run in the directory containing stall/ and timeline/. Record counter differences, not static gauges."
    )
    parser.add_argument("engine_csv")
    parser.add_argument("dram_csv")
    args = parser.parse_args()
    clocks = {}
    for n in NAMES:
        with np.load("timeline/" + n + ".seconds.npz") as series_file:
            clocks[n] = series_file["utc"]
            if not np.all(np.diff(clocks[n]) == 1):
                raise ValueError((n, "nonconsecutive clock"))
    lo = max(clocks[n][0] for n in NAMES[2:])
    hi = min(clocks[n][-1] + 1 for n in NAMES[2:])
    data = []
    dram = []
    for n in NAMES:
        x = series(n)
        for label, L, R in (
            [("all", clocks[n][0], clocks[n][-1] + 1)]
            if n in NAMES[:2]
            else [("overlap", lo, hi), ("middle", lo + 300, hi - 300)]
        ):
            rows = get(n, x, L, R, label)
            summarize(n, rows)
            data += rows
            if label != "middle":
                dram.extend(recall(n, L, R))
    write(args.engine_csv, data)
    write(args.dram_csv, dram)
