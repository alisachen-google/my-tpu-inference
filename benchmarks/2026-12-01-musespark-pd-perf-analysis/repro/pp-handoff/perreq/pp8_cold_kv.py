"""Join cold PP8 requests to their prior completion and to rank-zero cache counters.

Execute below the authorized profile root. Do not publish individual IDs, URLs,
or logs. Input tree identifiers are for this retrospective comparison only.
"""

import argparse
import gzip
import itertools
import math
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import orjson
from pp8_decode_supply import server
from pp8_rehome_replay import names, output, read_client, read_run

WEST = names[:4]


def counters(n):
    data = defaultdict(dict)
    with gzip.open("stall/" + n + ".engine_metrics.txt.gz", "rt") as f:
        for line in f:
            time, worker, z, val = line.split()
            if not all(x in z for x in ('pp_rank="0"', 'tp_rank="0"')):
                continue
            key = z.split("{")[0].removeprefix("sglang:")
            if key in ("load_back_tokens_total", "hicache_backup_tokens_total"):
                if 'pool="kv"' not in z:
                    continue
            elif key not in (
                "evicted_tokens_total",
                "hicache_host_used_tokens",
                "kv_available_tokens",
                "kv_evictable_tokens",
                "kv_used_tokens",
            ):
                continue
            t = int(time)
            if (
                t in data[worker, key]
                or float(val) < 0
                or not math.isfinite(float(val))
            ):
                raise ValueError("metric collision or invalid value")
            data[worker, key][t] = int(float(val))
    return data


def diag(n, lens):
    events = defaultdict(list)
    marker = b" TP0 " if n == WEST[3] else b" PP0 "
    with gzip.open("stall/" + n + ".prefill.gz", "rb") as f:
        for raw in f:
            if marker not in raw[:50] or b"Recompute diag: rid=" not in raw[:108]:
                continue
            values = dict(re.findall(r"(\w+)=([^ ]+)", raw.decode().strip()))
            length = int(values["isl"])
            if length not in lens:
                continue
            t = int(
                datetime.fromisoformat(raw[1:20].decode())
                .replace(tzinfo=UTC)
                .timestamp()
            )
            if int(values["prefix"]) + int(values["uncached"]) != length:
                raise ValueError("diag")
            events[length].append((t, values))
    return events


def load(n):
    _, _, obs = read_run(n)
    meta = {}
    with open("perreq/" + n + ".jsonl", "rb") as src:
        for raw in src:
            m = orjson.loads(raw)["metadata"]
            if m["benchmark_phase"] != "profiling" or m["was_cancelled"]:
                continue
            turn = tuple(
                m[key]
                for key in (
                    "conversation_id",
                    "turn_index",
                    "source_trace_id",
                    "source_outer_idx",
                    "agent_depth",
                )
            )
            if turn in meta:
                raise ValueError("nonunique turn")
            meta[turn] = m
    for v in obs:
        m = meta[v["turn"]]
        if m["x_correlation_id"] != v["key"]:
            raise ValueError("key")
        v["root"] = m["root_correlation_id"] or v["key"]
    return obs


def pressure(x, start, end, owner):
    # Restrict samples to the idle interval, allowing up to three 8s
    # scrapes after the clock tag. The inner samples give only partial coverage.
    keys = [(w, "evicted_tokens_total") for w in ["prefill0", "decode1", "decode2"]]
    keys.extend(
        [
            ("prefill0", z)
            for z in (
                "load_back_tokens_total",
                "hicache_backup_tokens_total",
                "hicache_host_used_tokens",
            )
        ]
    )
    times = sorted(
        t
        for t in set.intersection(*(set(x[k]) for k in keys))
        if start <= t and t + 24 <= end
    )
    if len(times) < 2:
        return {"samples": len(times)}

    def diff(key):
        a = [x[key][t] for t in times]
        if any(u > v for u, v in itertools.pairwise(a)):
            raise ValueError("counter reset")
        return a[-1] - a[0]

    return {
        "samples": len(times),
        "sample_span_s": times[-1] - times[0],
        "p_full_evictions": diff(keys[0]),
        "old_d_full_evictions": diff(keys[1 + owner]),
        "peer_d_full_evictions": diff(keys[2 - owner]),
        "p_full_load": diff(keys[3]),
        "p_full_backup": diff(keys[4]),
        "p_host_max": max(x[keys[5]][t] for t in times),
    }


def measure(n, selected):
    client = read_client(n)
    obs = load(n)
    idx = {x["turn"]: x for x in obs}
    if len(idx) != len(obs):
        raise ValueError("duplicate requests")
    data = counters(n)
    events = diag(n, {client[k][0] for k in selected})
    for k in selected:
        e = idx[k]
        i, _, h, new, _, ttft = client[k]
        first = e["start"] + ttft / 1000
        if (e["inp"], e["hit"]) != (i, h):
            raise ValueError("content")
        scope = "tree" if k[1] == 0 else "key"
        candidates = [
            v
            for v in obs
            if v["end"] <= e["start"]
            and (v["key"] == e["key"] if scope == "key" else v["root"] == e["root"])
        ]
        old = max(candidates, key=lambda v: v["end"])
        gap = e["start"] - old["end"]
        rows = [z for t, z in events[i] if e["start"] - 1 <= t <= first + 1]
        ambiguous = (
            sum(
                v["inp"] == i
                and v["start"] - 1 <= first + 1
                and v["start"] + client[v["turn"]][5] / 1000 + 1 >= e["start"] - 1
                for v in obs
            )
            > 1
        )
        if ambiguous or len({z["rid"] for z in rows}) > 1:
            raise ValueError("ambiguous match")
        p = pressure(data, old["end"], e["start"], server(old["decision"]))
        row = {
            "run": n,
            "anchor": selected[k],
            "input": i,
            "hit": h,
            "new": new,
            "ttft_s": round(ttft / 1000, 3),
            "route": e["policy"],
            "prior": scope,
            "previous_input": old["inp"],
            "gap_s": round(gap, 3),
            "same_d": old["decision"] == e["decision"],
            "diag_count": len(rows),
        }
        for key in (
            "full_kv_hit",
            "host_promised",
            "host_loaded",
            "prefix",
            "uncached",
        ):
            row["first_" + key] = int(rows[0][key]) if rows else ""
            row["last_" + key] = int(rows[-1][key]) if rows else ""
        row.update(p)
        yield row


def main(dest):
    a, b = read_client(WEST[0]), read_client(WEST[3])
    selected = {k: a[k][0] for k in a if k in b and b[k][2] - a[k][2] >= 262144}
    if len(selected) != 4:
        raise ValueError("unexpected comparison")
    rows = [v for n in WEST for v in measure(n, selected)]
    if len(rows) != 16:
        raise ValueError("missing pair")
    output(rows, dest / "PP8_COLD_KV_JAN02.csv")
    for v in rows:
        print(
            *(
                v.get(k, "-")
                for k in (
                    "run",
                    "input",
                    "hit",
                    "prior",
                    "same_d",
                    "gap_s",
                    "diag_count",
                    "first_full_kv_hit",
                    "first_host_loaded",
                    "samples",
                    "sample_span_s",
                    "p_full_evictions",
                    "old_d_full_evictions",
                )
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    main(parser.parse_args().dest)
