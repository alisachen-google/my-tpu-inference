"""Join PP0 cache diagnostics and client clocks to full Perfetto seconds.

Input is a private profiling directory. Run pp_busy_ranks.py with --timeline
first. Outputs contain aggregates only. Compare seconds with a measured or
recent P queue, and split complete PP0 report intervals at the median ack
wait per second. A client decode interval is the time from the first to
the last received token. It is not a per-token server-side timestamp.
"""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import re

import numpy as np
import orjson

from pp8_shape_mix import read


def clients(name, start, count):
    spans = []
    with read(Path("perreq", name + ".jsonl")) as stream:
        for line in stream:
            row = orjson.loads(line)
            m, stats = row["metadata"], row["metrics"]
            if m["benchmark_phase"] != "profiling" or m["was_cancelled"]:
                continue
            first = stats["time_to_first_token"]["value"] / 1000
            duration = stats["decode_duration"]["value"] / 1000
            t = (m["request_start_ns"] - start * 10**9) / 1e9 + first
            if min(first, duration) < 0 or t + duration > (
                m["request_end_ns"] / 1e9 - start + 0.01
            ):
                raise ValueError("client times out of order")
            spans.append((t, t + duration))
    bounds = np.array(spans)

    # Count the aggregate time inside all stream intervals per full second.
    def integral(times):
        t = np.clip(times, 0.0, count)
        i = t.astype(int)
        x = np.bincount(i, minlength=count + 1)
        return (np.cumsum(x) - np.bincount(i, t - i, minlength=count + 1))[:-1]

    streams = (integral(bounds[:, 0]) - integral(bounds[:, 1])) / 2
    expected = np.sum(np.diff(np.clip(bounds, 0, count), axis=1)) / 2
    if min(streams) < -1e-7 or abs(sum(streams) - expected) > 1e-6:
        raise ValueError("stream duration mismatch")
    return streams


def host(name, utc):
    work = np.zeros((3, len(utc)), dtype=np.int64)
    windows = []
    with read(Path("stall", name + ".prefill.gz")) as stream:
        for raw in stream:
            if b" PP0 " not in raw[:48] or not (
                b"] Prefill batch, " in raw or b"] Cache wait diag over " in raw
            ):
                continue
            t = datetime.fromisoformat(raw[1:20].decode()).replace(tzinfo=timezone.utc)
            i = int(t.timestamp()) - utc[0]
            if b"] Prefill batch, " in raw:
                if 0 <= i < len(utc):
                    keys = dict(re.findall(rb"#([\w-]+): (\d+)", raw))
                    work[:, i] += [
                        int(keys[k])
                        for k in (b"new-token", b"hbm-hit-token", b"host-hit-token")
                    ]
                continue
            # Timestamps and spans in the log are both rounded to seconds.
            span = int(re.search(rb"diag over (\d+)s", raw)[1])
            if i < span + 1 or i > len(utc) - 1:
                continue
            times = dict(re.findall(rb"(\w+) \d+ / (\d+) ms", raw))
            tokens = raw.split(b"; tokens: ")[1].split(b"; ")[0]
            counts = dict(re.findall(rb"(\w+) (\d+)", tokens))
            windows.append(
                (
                    i - span,
                    i,
                    int(times.get(b"ack_wait", 0)),
                    int(times.get(b"init_load_back", 0)),
                    int(counts.get(b"backup_sync", 0)),
                    int(counts.get(b"backup_async", 0)),
                )
            )
    return work, windows


def summarize(folder, name):
    with np.load(folder / (name + ".seconds.npz")) as z:
        utc = z["utc"]
        queue = z["queue"]
        if not np.all(np.diff(utc) == 1) or len(utc) != len(queue):
            raise ValueError("bad timebase")
        data = {k: z[k] for k in ("P0_busy", "P0_forward", "D0_busy", "D1_busy")}
    data["streams_per_D"] = clients(name, int(utc[0]), len(utc))
    work, windows = host(name, utc)
    data.update(zip(("new_per_s", "hbm_match_per_s", "host_match_per_s"), work))
    data["queue5_fraction"] = queue >= 5

    def cond(group, indices, reports=()):
        row = dict(name=name, group=group, seconds=len(indices), reports=len(reports))
        row.update({k: round(float(v[indices].mean()), 6) for k, v in data.items()})
        for j, key in enumerate(
            (
                "ack_wait_ms_s",
                "init_load_back_ms_s",
                "sync_backup_tok_s",
                "async_backup_tok_s",
            ),
            2,
        ):
            row[key] = (
                round(sum(w[j] for w in reports) / len(indices), 5) if reports else ""
            )
        return row

    for label, mask in (
        ("all", queue >= -1),
        ("queue_lt5", (queue >= 0) & (queue < 5)),
        ("queue_ge5", queue >= 5),
        ("unknown", queue < 0),
    ):
        if mask.any():
            yield cond(label, np.flatnonzero(mask))
    ordered = sorted(windows, key=lambda w: w[2] / (w[1] - w[0]))
    mid = len(ordered) // 2
    for label, subset in (("ack_lower", ordered[:mid]), ("ack_upper", ordered[mid:])):
        idx = np.concatenate([np.arange(w[0], w[1]) for w in subset])
        yield cond(label, idx, subset)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("runs", nargs="+")
    a = p.parse_args()
    result = [r for name in a.runs for r in summarize(a.folder, name)]
    with a.out.open("w") as f:
        w = csv.DictWriter(f, list(result[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(result)
