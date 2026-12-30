"""Analyze static data by turn, with server clocks quantized to seconds. Do not keep raw logs."""

import argparse
import collections
import datetime as dt
import gzip
import json
import re
from pathlib import Path
import statistics

STAMP = re.compile(rb"^\[(20\d\d-\d\d-\d\d \d\d:\d\d:\d\d) PP0 [^\]]+\] (.*)")
CACHE = re.compile(
    rb"#(new-token|cached-token|hbm-hit-token|host-hit-token|queue-req|inflight-req): (\d+)"
)


def timing(filename):
    """Use only complete 24-row rounds. Compute the gap to the penultimate finish."""
    items = collections.defaultdict(dict)
    with gzip.open(filename, "rb") as handle:
        for line in handle:
            if b"PDBENCH {" not in line:
                continue
            for payload in line.split(b"PDBENCH ")[1:]:
                event = json.JSONDecoder().raw_decode(payload.decode())[0]
                p = event.get("phase", "")
                if not re.fullmatch(r"long[1-6]", p):
                    continue
                key = event["i"] if event["kind"] == "row" else event["kind"]
                if key in items[p] and items[p][key] != event:
                    raise ValueError("conflicting records")
                items[p][key] = event
    spans = []
    for i in range(1, 7):
        key = "long" + str(i)
        v = items[key]
        if set(v) != set(range(24)) | {"begin", "end"} or v["end"]["errors"]:
            raise ValueError("incomplete or failed round")
        x, y = v["begin"]["epoch"], v["end"]["epoch"]
        rows = sorted((v[j] for j in range(24)), key=lambda k: k["end"])
        caps = [r for r in rows if r["finish"] == "length"]
        if not (
            x < y
            and abs(y - x - v["end"]["seconds"]) < 1.0
            and all(r["end"] >= r["start"] for r in rows)
        ):
            raise ValueError("invalid client timing")
        if spans and spans[-1][1] > x:
            raise ValueError("overlapping client turns")
        summary = dict(
            turn=i,
            wall=round(v["end"]["seconds"], 4),
            total_out=sum(r["osl"] for r in rows),
            max_out=max(r["osl"] for r in rows),
            capped=len(caps),
            missing=sum(r["score"].count("M") for r in rows),
            ttft=round(statistics.mean(r["ttft"] for r in rows), 4),
            last_gap=round(rows[-1]["end"] - rows[-2]["end"], 4),
            last_is_cap=rows[-1]["finish"] == "length",
            right=sum(r["score"].count("R") for r in rows),
        )
        spans.append((x, y, summary))
    return spans


def stats(server, spans):
    """Treat events within a second of a boundary as ambiguous when multiple turns fit."""
    counters = [collections.Counter() for _ in spans]
    times = {}
    seen = set()
    ambiguous = collections.Counter()
    with gzip.open(server, "rb") as handle:
        for line in handle:
            if b" PP0 " not in line:
                continue
            m = STAMP.match(line)
            if not m:
                continue
            stamp, body = m.groups()
            if stamp not in times:
                times[stamp] = (
                    dt.datetime.fromisoformat(stamp.decode())
                    .replace(tzinfo=dt.timezone.utc)
                    .timestamp()
                )
            second = times[stamp]
            ix = [
                i for i, (a, b, _) in enumerate(spans) if a < second + 1 and b > second
            ]
            if not ix:
                continue
            c = ambiguous if len(ix) > 1 else counters[ix[0]]
            if body.startswith(b"Prefill batch,"):
                fields = {k.decode(): int(x) for k, x in CACHE.findall(body)}
                if "new-token" not in fields:
                    raise ValueError("no work metric")
                c["steps"] += 1
                c["tokens"] += fields["new-token"]
                if fields.get("queue-req", 0) > 0:
                    c["queued"] += 1
                for k in ("hbm-hit-token", "host-hit-token", "cached-token"):
                    c[k] += fields.get(k, 0)
            elif body.startswith(b"[dram-offload-trace]"):
                ev = re.search(rb"\bev=(\w+)", body)
                if ev:
                    c[ev[1].decode()] += 1
            elif body.startswith(b"Recompute diag:"):
                vals = dict(re.findall(rb"(\w+)=(\S+)", body))
                ident = vals[b"rid"]
                if ident in seen:
                    continue
                seen.add(ident)
                c["first_uncached"] += int(vals[b"uncached"])
                if vals[b"swa_branch"] != b"None":
                    full = int(vals[b"full_kv_hit"])
                    used = int(vals[b"prefix"])
                    if full > used:
                        c["branch_count"] += 1
                        c["full_minus_used"] += full - used
                        if used == 0:
                            c["branch_with_zero_used"] += 1
    return dict(
        rounds=[
            dict(summary, server=dict(c))
            for (_, _, summary), c in zip(spans, counters, strict=True)
        ],
        ambiguous=dict(ambiguous),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job")
    ap.add_argument("--directory", type=Path, default=Path("stall"))
    args = ap.parse_args()
    if not re.fullmatch(r"[-a-z0-9]+", args.job):
        ap.error("expected name")
    client = args.directory / (args.job + ".static.gz")
    server = args.directory / (args.job + ".prefill.gz")
    print(json.dumps(stats(server, timing(client)), indent=2))
