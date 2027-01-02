"""Profile only PP0 for the ranked jobs, from the private directory with stall/ and perreq/.

Run pp8_curve_top2.py first. No prompt data is read from the benchmark input.
Report PP0 calls and *scheduler* prefix matches. On continuation chunks the logged
match excludes previous chunks. Count only positive singleton matches in the
context analysis. The diagnostics are nested, so do not sum their durations.
"""

from contextlib import redirect_stdout
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

import orjson

from pp8_curve_top2 import check, rows
from pp_busy_ranks import archive
from pp_cache_wait import aggregate


def read(path):
    if path.is_file():
        return archive(path, "")
    (packed,) = path.parent.glob(path.name + ".__*.zst")
    resolved = packed.resolve(strict=True)
    raw = resolved.with_suffix("")
    if raw.exists():
        raise ValueError(f"Ambiguous source for {path}")
    return archive(raw, resolved.suffix)


def timed(name):
    records = []
    with read(Path("perreq", name + ".jsonl")) as stream:
        for line in stream:
            meta = orjson.loads(line)["metadata"]
            if meta["benchmark_phase"] == "profiling" and not meta["was_cancelled"]:
                records.append((meta["request_start_ns"], meta["request_end_ns"]))
    lo, hi = min(t[0] for t in records), max(t[1] for t in records)
    digest = json.loads(Path("stall", name + ".digest.json").read_bytes())
    if (
        len(records) != digest["good"]
        or len(records) != digest["profiled"]
        or digest["output_error"]
        or abs((hi - lo) / 1e9 - digest["secs"]) > 0.011
    ):
        raise ValueError(name)
    return lo // 10**9, hi // 10**9


def collect(name, start, end):
    calls, reports = [], []
    with read(Path("stall", name + ".prefill.gz")) as stream:
        for line in stream:
            if b" PP0 " not in line[:50]:
                continue
            if (
                b"] Cache wait diag over " in line
                or b"] HiCache copy-ahead over " in line
            ):
                reports.append(
                    (line[12:20].decode(), "PP0", line.split(b"] ", 1)[1].decode())
                )
                continue
            if b"] Prefill batch, " not in line:
                continue
            t = datetime.fromisoformat(line[1:20].decode()).replace(tzinfo=timezone.utc)
            if not start < t.timestamp() < end:
                continue
            fields = dict(re.findall(rb"#([\w-]+): (\d+)", line))
            n, q, cache, hbm, host, wait = (
                int(fields[key])
                for key in (
                    b"new-seq",
                    b"new-token",
                    b"cached-token",
                    b"hbm-hit-token",
                    b"host-hit-token",
                    b"queue-req",
                )
            )
            if cache != hbm + host or n < 1 or q < 1:
                raise ValueError(f"Invalid batch for {name}")
            calls.append((q, n, cache, hbm, host, wait))
    diag = list(aggregate(name, reports, start % 86400, end % 86400))
    if not calls:
        raise ValueError(f"No PP0 batches for {name}")
    return calls, diag[0] if diag else {}


def summarize(row):
    name = row["name"]
    start, end = timed(name)
    a, d = collect(name, start, end)
    out = {k: row[k] for k in ("lower", "rank", "name", "job")}
    new, _, _, hbm, host, _ = map(sum, zip(*a))
    out.update(
        seconds=end - start - 1,
        calls=len(a),
        new_tok=new,
        hbm_match=hbm,
        host_match=host,
        new_per_call=round(new / len(a), 2),
    )
    for key, subset in (
        ("le1024", [b for b in a if b[0] <= 1024]),
        ("ge4096", [b for b in a if b[0] >= 4096]),
        ("eq8192", [b for b in a if b[0] == 8192]),
        ("multi", [b for b in a if b[1] > 1]),
        ("queue5", [b for b in a if b[5] >= 5]),
        ("solo_match", [b for b in a if b[1] == 1 and b[2] > 0]),
        ("solo_128k", [b for b in a if b[1] == 1 and b[2] >= 131072]),
        (
            "solo_128k_le1024",
            [b for b in a if b[1] == 1 and b[2] >= 131072 and b[0] <= 1024],
        ),
        (
            "solo_128k_eq8192",
            [b for b in a if b[1] == 1 and b[2] >= 131072 and b[0] == 8192],
        ),
    ):
        out[key + "_calls"] = len(subset)
        out[key + "_new"] = sum(b[0] for b in subset)
    # Four offsets on a global 1024-token block with 256-token pages.
    # Cache hits do not identify a physical page number or an SWA hit.
    for phase in (0, 256, 512, 768):
        out[f"solo_page_offset_{phase}"] = sum(
            n == 1 and hit >= 2048 and hit % 1024 == phase for _, n, hit, *_ in a
        )
    out["solo_nonpage"] = sum(
        n == 1 and hit >= 2048 and hit % 256 != 0 for _, n, hit, *_ in a
    )
    for k in (
        "wall",
        "sync_wait_ms",
        "ack_wait_ms",
        "init_load_back_ms",
        "init_load_back_tokens",
        "backup_sync_tokens",
        "backup_async_tokens",
        "larger_than_window_tok",
        "past_window_tok",
        "reason_tokens",
    ):
        out["diag_" + k] = d.get(k)
    return out


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        check()
    w = None
    for row in rows("PP8_CURVE_STACKS_JAN02.csv"):
        res = summarize(row)
        if w is None:
            w = csv.DictWriter(sys.stdout, list(res), lineterminator="\n")
            w.writeheader()
        w.writerow(res)
        sys.stdout.flush()
