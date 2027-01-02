"""Join each job locally and aggregate the same replay turns across two jobs.

The only exported observations are counts, input lengths, generated lengths and
timings. The session fingerprint identifies a shared prefix of 1,024 tokens.
It is insufficient to establish availability of a particular KV snapshot.
"""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import re


def routing(path):
    entries = {}
    with path.open() as f:
        for line in f:
            parts = line.split("[MiniLB] routing decision ", 1)
            if len(parts) != 2:
                continue
            row = json.loads(parts[1])
            room = str(row["room"])
            if row["pool"] != "decode" or room == "0":
                continue
            assert room not in entries
            dt = datetime.fromisoformat(line[1:20]).replace(tzinfo=timezone.utc)
            row["ts"] = int(dt.timestamp())
            entries[room] = row
    return entries


def read_logs(folder, name, prefix):
    event = defaultdict(dict)
    backup = defaultdict(list)
    for role in ("prefill", "decode0", "decode1"):
        rank = b" PP0 " if role == "prefill" else b" TP0 "
        with gzip.open(folder / (prefix + name + "." + role + ".gz")) as f:
            for line in f:
                if b"[dram-offload-trace]" not in line:
                    continue
                before, _, payload = line.rpartition(b"[dram-offload-trace]")
                # A JSON diagnostic may have been prepended by another writer.
                head = before[before.rfind(b"[20"):]
                if rank not in head[:48]:
                    continue
                part = payload.decode()
                fields = dict(re.findall(r"(\w+)=(\S+)", part))
                kind = fields["ev"]
                if kind == "store_push" and fields.get("result") == "stored":
                    t = datetime.fromisoformat(head[1:20].decode()).replace(tzinfo=timezone.utc)
                    backup[fields["sid"]].append((int(t.timestamp()), role, int(fields["len"])))
                if kind not in ("admit", "bootstrap", "store_offer") or fields["room"] == "0":
                    continue
                key = fields["room"]
                assert key not in event[kind]
                event[kind][key] = dict(fields, role=role)
    return event, backup


def joined(root, name, router, prefix):
    routes = routing(router)
    logs, backup = read_logs(root / "stall", name, prefix)
    choices = defaultdict(list)
    for room, r in routes.items():
        if room not in logs["admit"]:
            continue
        e = logs["admit"][room]
        choices[r["key"], int(e["prompt"]), int(e["device"])+int(e["host"])].append(room)
    result = {}
    used = set()
    with (root / "perreq" / (name + ".jsonl")).open() as f:
        for line in f:
            item = json.loads(line)
            m = item["metadata"]
            if m["benchmark_phase"] != "profiling" or m["was_cancelled"]:
                continue
            assert not item.get("error")
            key = tuple(m[k] for k in ("conversation_id", "turn_index", "source_trace_id",
                                       "source_outer_idx", "agent_depth"))
            p, y, h, tt = [item["metrics"][k]["value"] for k in (
                "input_sequence_length", "output_sequence_length",
                "usage_prompt_cache_read_tokens", "time_to_first_token")]
            opts = choices[m["x_correlation_id"], p, h]
            start, end = [m[k] // 10**9 for k in ("request_start_ns", "request_end_ns")]
            candidates = [room for room in opts if start <= routes[room]["ts"] <= end]
            if len(candidates) != 1:
                continue
            room, = candidates
            assert room not in used and key not in result
            used.add(room)
            e = logs["admit"][room]
            offer = logs["store_offer"][room]
            r = routes[room]
            prior = max((s for s in backup[e["sid"]] if s[0] < r["ts"]), default=None)
            loads = [v for _, v in r["sampled_references"]]
            result[key] = dict(
                new=p-h, out=y, prompt=p, hit=h, ttft_ms=tt, route=r["policy"],
                ratio=max(loads)/max(1, min(loads)),
                d=offer["role"], offered=int(offer["offered_pages"]),
                reason=offer["reason"], recalled=int(logs["bootstrap"][room]["recalled"]),
                prior_on_same_d=int(prior[1] == offer["role"]) if prior else None,
                sid_match=int(offer["sid"] == e["sid"]))
    return result


def compare(a, b):
    mutual = sorted(a.keys() & b.keys(), key=str)
    groups = defaultdict(list)
    for k in mutual:
        groups[a[k]["route"], b[k]["route"]].append(k)
    for (frm, to), keys in [(("all", "all"), mutual)] + sorted(groups.items()):
        d = dict(from_route=frm, to_route=to, turns=len(keys),
                 output_equal=sum(a[k]["out"] == b[k]["out"] for k in keys),
                 same_lengths=sum(a[k]["prompt"] == b[k]["prompt"] and a[k]["out"] == b[k]["out"] for k in keys),
                 max_input_difference=max(abs(a[k]["prompt"]-b[k]["prompt"]) for k in keys))
        for prefix, runs in (("a", a), ("b", b)):
            for f in ("prompt", "new", "out", "recalled"):
                d[prefix+"_"+f] = sum(runs[k][f] for k in keys)
            d[prefix+"_no_offer"] = sum(runs[k]["reason"] == "not_stored" for k in keys)
            d[prefix+"_soft_to_150"] = sum(
                runs[k]["route"] == "fallback_overloaded" and runs[k]["ratio"] <= 1.5
                for k in keys)
        d["new_delta"] = d["b_new"]-d["a_new"]
        yield d


def write(out, rows):
    with out.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("runs", nargs=2)
    p.add_argument("--routers", type=Path, nargs=2, required=True)
    p.add_argument("--prefix", default="", help="Optional rank-filtered log filename prefix")
    opt = p.parse_args()
    a, b = [joined(opt.root, n, r, opt.prefix) for n, r in zip(opt.runs, opt.routers)]
    print("linked", len(a), len(b))
    tables = list(compare(a, b))
    write(opt.out, tables)
    mutual = sorted(a.keys() & b.keys(), key=str)
    order = sorted(mutual, key=lambda k: b[k]["new"]-a[k]["new"])
    for k in order[:3] + order[-3:]:
        print(a[k], b[k])
