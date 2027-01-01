"""Analyze per-rank cache wait records over whole reporting intervals only."""

import argparse
import collections
import csv
import gzip
import re
import sys
from pathlib import Path


def seconds(t):
    h, m, s = map(int, t.split(":"))
    return 3600 * h + 60 * m + s


def lines(src):
    with gzip.open(src, "rb") as f:
        for line in f:
            if b"Cache wait diag over " not in line and b"HiCache " not in line:
                continue
            m = re.match(
                rb"^\[20[0-9-]+ (\d\d:\d\d:\d\d) ((?:PP|TP)\d+).*?PID\d+\] (.*)", line
            )
            if m is not None:
                t, rank, s = [x.decode("utf8", "ignore") for x in m.groups()]
                if s.startswith(
                    (
                        "Cache wait diag over ",
                        "HiCache write_back ",
                        "HiCache copy-ahead over ",
                    )
                ):
                    yield t, rank, s


def aggregate(n, src, start, end):
    span = (end - start) % 86400
    if not span:
        raise ValueError("need a run shorter than one day")

    def whole(stamp, dur):
        # Logs round to seconds. Discard both partial boundary reports.
        elapsed = (seconds(stamp) - start) % 86400
        return dur >= 1 and dur + 1 <= elapsed <= span - 1

    counts = collections.defaultdict(collections.Counter)
    for stamp, rank, msg in src:
        c = counts[rank]
        if m := re.search(r"copy-ahead: (\d+) tokens copied", msg):
            c["copy_window"] = int(m[1])
        if m := re.search(
            r"free-ahead: acked victims are demoted while fewer than (\d+)", msg
        ):
            c["free_target"] = int(m[1])
        if "free-ahead is off under pipeline parallelism" in msg:
            c["off_by_pp"] = 1
        if msg.startswith("HiCache copy-ahead over "):
            m = re.match(
                r"HiCache copy-ahead over (\d+)s: (\d+) copies issued \((\d+) tokens\), (\d+) acked after (\d+) ms mean, (\d+) ms longest; in flight now (\d+) \((\d+) tokens\); (\d+) evictions waited for (\d+) window copies \((\d+) ms\)",
                msg,
            )
            if not m:
                raise ValueError("unrecognized copy-ahead report")
            dur, issued, tokens, acked, mean, longest, _, _, ev, deps, ms = map(
                int, m.groups()
            )
            if whole(stamp, dur):
                c["ahead_seconds"] += dur
                c["ahead_reports"] += 1
                c["issued"] += issued
                c["ahead_tokens"] += tokens
                c["acked"] += acked
                c["ack_age_ms"] += acked * mean
                c["max_age_ms"] = max(c["max_age_ms"], longest)
                c["wait_evicts"] += ev
                c["wait_copies"] += deps
                c["wait_ms"] += ms
            continue
        if not (m := re.search(r"Cache wait diag over (\d+)s: (.+)", msg)):
            continue
        dur = int(m[1])
        if not whole(stamp, dur):
            continue
        entries = m[2].split("; ")
        c["reports"] += 1
        c["seconds"] += dur
        for key, calls, ms in re.findall(r"(\w+) (\d+) / (\d+) ms", entries[0]):
            c[key + "_calls"] += int(calls)
            c[key + "_ms"] += int(ms)
        for x in entries[1:]:
            if x.startswith("tokens: "):
                for key, val in re.findall(r"(\w+) (\d+)", x):
                    c[key + "_tokens"] += int(val)
            if x.startswith("sync backups: "):
                for key, amt, tok in re.findall(r"(\w+) (\d+) / (\d+) tok", x):
                    c[key + "_n"] += int(amt)
                    c[key + "_tok"] += int(tok)
    for rank, c in sorted(counts.items()):
        r = dict(
            run=n,
            rank=rank,
            complete_intervals=c["reports"],
            wall=c["seconds"],
            copy=c.get("copy_window"),
            reserve=0 if c["off_by_pp"] else c.get("free_target"),
            disabled=c["off_by_pp"],
        )
        for k in (
            "evict_for_alloc",
            "ack_wait",
            "sync_wait",
            "backup_sync",
            "backup_async",
            "evict_host",
            "init_load_back",
            "check_events",
        ):
            for suffix in ("_calls", "_ms"):
                r[k + suffix] = c[k + suffix]
        for k in ("backup_sync", "backup_async", "init_load_back"):
            r[k + "_tokens"] = c.get(k + "_tokens")
        for k in ("larger_than_window", "past_window", "no_copy_ahead", "other"):
            r[k + "_n"] = c[k + "_n"]
            r[k + "_tok"] = c[k + "_tok"]
        reasons = [k for k in c if k.endswith("_tok")]
        r["reason_tokens"] = sum(c[k] for k in reasons)
        r["reason_calls"] = sum(c[k[:-4] + "_n"] for k in reasons)
        r["reason_kinds"] = ",".join(sorted(k[:-4] for k in reasons))
        for k in (
            "ahead_seconds",
            "ahead_reports",
            "issued",
            "ahead_tokens",
            "acked",
            "max_age_ms",
            "wait_evicts",
            "wait_copies",
            "wait_ms",
        ):
            r[k] = c[k] if c["ahead_reports"] else None
        r["weighted_ack_age_ms"] = (
            round(c["ack_age_ms"] / c["acked"], 2) if c["acked"] else None
        )
        yield r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--selected", type=Path)
    p.add_argument("--ahead", type=Path)
    p.add_argument("jobs", nargs="+")
    a = p.parse_args()
    w = None
    for n in a.jobs:
        m = re.search(
            r"timed window (\d\d:\d\d:\d\d) to (\d\d:\d\d:\d\d)",
            Path("stall", n + ".collect.txt").read_text(),
        )
        start, end = map(seconds, m.groups())
        if a.selected:
            src = (
                line.split(" ", 2)
                for d in (a.selected, a.ahead)
                if d is not None
                for line in (d / (n + ".diag")).read_text().splitlines()
            )
        else:
            src = lines(Path("stall", n + ".prefill.gz"))
        for row in aggregate(n, src, start, end):
            if w is None:
                w = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
                w.writeheader()
            w.writerow(row)
