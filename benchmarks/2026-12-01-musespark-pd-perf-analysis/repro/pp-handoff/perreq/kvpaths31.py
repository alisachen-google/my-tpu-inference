"""Aggregate PP KV paths from private AgentX diagnostics. No prompt or key output.

Inputs: <stall>/<name>.{collect.txt,prefill.kv.json,decode.kv.json,
decode2.kv.json,digest.json,perfetto.json}; <events>/<name>/*.part; and
<diag>/<name>.dat, lines containing 'Cache wait diag over', 'Cache DMA queued
over' or 'Raiden KV transfer ready:' filtered from the prefill server log.
Only rank-zero counters are used. --all-events includes warm-up for the event
file cross-check only. Counter windows use the timestamp at the end of the
minute. D2H counts from backup_* are wrapper return tokens, not wire bytes.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import mean

PAGE = 256


def quantiles(xs):
    xs = sorted(xs)
    return [round(xs[int(p * (len(xs) - 1))], 4) for p in (0.5, 0.9, 0.99)] if xs else []


def read_events(folder, contains):
    events = defaultdict(list)
    for file in sorted(folder.glob("*.part")):
        with file.open(errors="replace") as stream:
            for line in stream:
                if "[dram-offload-trace]" not in line or not line.startswith("[20"):
                    continue
                row = dict(re.findall(r"(\w+)=(\S+)", line))
                row["active"] = contains(line[12:20])
                events[row["ev"]].append(row)
    return events


def unique(records):
    by_room = {}
    for row in records:
        key = row["room"]
        by_room[key] = None if key in by_room else row
    return by_room


def event_counts(events, all_events):
    def rows(event):
        return [x for x in events[event] if all_events or x["active"]]

    def total(items, k):
        return sum(int(x.get(k, 0)) for x in items)

    admitted = rows("admit")
    decisions = rows("recall_decision")
    pushed = rows("push_begun")
    stored = rows("store_push")
    landed = rows("recall_landed")
    full_here = unique(events["recall_eval"])
    windows = unique(events["recall_offer"])
    suffixes = unique(events["recall_suffix_landed"])
    repairs = unique(events["recall_window_landed"])
    did_boot = unique(events["bootstrap"])
    did_admit = unique(events["admit"])
    overlap = Counter()
    times = defaultdict(list)
    for row in landed:
        room, depth = row["room"], int(row["pages"]) * PAGE
        m = full_here.get(room)
        times["all"].append(float(row["took"]))
        if not m:
            overlap["no_unique_eval"] += 1
            continue
        assert int(m["offered"]) == depth
        held = min(depth, int(m["device"]) + int(m["host"]))
        overlap["evals"] += 1
        overlap["held"] += held
        overlap["hbm"] += min(depth, int(m["device"]))
        overlap["host"] += max(0, held - int(m["device"]))
        overlap["partial"] += int(0 < held < depth)
        overlap["covered_locally"] += int(held == depth)
        times["with_hit" if held else "zero_hit"].append(float(row["took"]))
        w = windows.get(room)
        if w:
            overlap["swa_pages"] += int(w.get("swa_pages", 0))
            overlap["matched_offer"] += 1
        overlap["skipped"] += int((suffixes.get(room) or {}).get("skipped_pages", 0))
        overlap["skipped"] += int((repairs.get(room) or {}).get("saved_full_pages", 0))
        b, a = did_boot.get(room), did_admit.get(room)
        if b and a and int(b["recalled"]):
            used = int(a["device"]) + int(a["host"])
            overlap["recalled_and_admitted"] += 1
            overlap["confirmed_depth"] += int(used >= depth)
            overlap["covered_on_admission"] += min(depth, used)
    stored_new = [x for x in stored if "new_pages" in x]
    already = [x for x in stored if x.get("reason") == "already_held"]
    assert all(int(x["len"]) == PAGE * (int(x["new_pages"]) + int(x["reused_pages"]))
               for x in stored_new)
    evicted = rows("host_evict")
    loss = Counter()
    for e in evicted:
        before = int(e["before"])
        dropped = before - int(e["after"])
        loss["removed_tokens"] += dropped
        if int(e.get("stored_len", 0)) < before:
            loss["no_full_backup"] += dropped
            loss["no_full_backup_events"] += 1
            if int(e.get("pushes_inflight", 0)) >= 4:
                loss["at_four_or_more"] += dropped
    return dict(
        admitted=len(admitted),
        device=total(admitted, "device"),
        host=total(admitted, "host"),
        prompt=total(admitted, "prompt"),
        pushes=len(pushed),
        proposed_pages=total(pushed, "pages"),
        proposed_swa=total(pushed, "swa_pages"),
        push_s=quantiles(float(x["secs"]) for x in rows("push_done") if "secs" in x),
        store_results=Counter(x.get("reason", x["result"]) for x in stored),
        new=total(stored_new, "new_pages"),
        reused=total(stored_new, "reused_pages"),
        already=total(already, "len") // PAGE,
        evictions=len(evicted),
        loss=loss,
        offers=Counter(x.get("reason") for x in rows("store_offer")),
        decisions=Counter(x["decision"] for x in decisions),
        filtered_pages=total([x for x in decisions if x["decision"] == "filtered"], "pages"),
        landed=len(landed),
        pages=total(landed, "pages"),
        late=len(rows("recall_late")),
        suffix=len(rows("recall_suffix_landed")),
        repairs=len(rows("recall_window_landed")),
        overlap=overlap,
        times={k: quantiles(v) for k, v in times.items()},
    )


def diagnostic(path, contains):
    tokens, ms, calls, minutes, reasons, dma = Counter(), Counter(), Counter(), 0, Counter(), Counter()
    with path.open(errors="replace") as lines:
        for line in lines:
            if not re.search(r" (PP|TP)0 ", line[:52]) or not contains(line[12:20]):
                continue
            if "Cache DMA queued over" in line:
                for key, value in re.findall(r"([\w.]+)=(\d+)", line):
                    dma[key] += int(value)
            if "Cache wait diag over" not in line or "; tokens: " not in line:
                continue
            minutes += 1
            for key, n, value in re.findall(r"(\w+) (\d+) / (\d+) ms", line):
                calls[key] += int(n)
                ms[key] += int(value)
            for key, num in re.findall(r"(\w+) (\d+)", line.split("; tokens: ")[1].split(";")[0]):
                tokens[key] += int(num)
            for key, count, num in re.findall(r"(\w+) (\d+) / (\d+) tok", line):
                reasons[key] += int(num)
    return dict(minutes=minutes, tokens=tokens, calls=calls, ms=ms, sync_reason=reasons, dma=dma)


def summarize(args, name):
    def data(tag):
        return json.loads((args.stall / f"{name}.{tag}.json").read_text())

    window = (args.stall / f"{name}.collect.txt").read_text().split()[2:5:2]
    start, end = args.interval or window
    if not args.interval and end < start:
        assert start > '12:00:00'

    def contains(t):
        return start <= t <= end if end >= start else t >= start or t <= end

    events = read_events(args.events / name, contains)
    assert events["admit"]
    prefill, profile = data("prefill.kv"), data("perfetto")
    live = [data(f"{leg}.kv").get("land", {}).get("sums") for leg in ("decode", "decode2")]
    active = {k: round(mean(r[2] for r in v["track"]), 3)
              for k, v in profile.items() if v.get("track")}
    d = data("digest")
    return dict(
        name=name, window=window, counters_interval=[start, end],
        score={k: d[k] for k in ("tpc", "otps", "p90", "good", "secs")},
        prefix=prefill["prefix"], capacity=prefill["totals"]["pool"],
        active=active, live=live, event_scope="all" if args.all_events else "timed",
        events=event_counts(events, args.all_events),
        local=diagnostic(args.diag / f"{name}.dat", contains),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for folder in ["stall", "events", "diag"]:
        p.add_argument("--" + folder, type=Path, required=True)
    p.add_argument("--interval", nargs=2, help="Override event and timer interval only")
    p.add_argument("--all-events", action="store_true")
    p.add_argument("name", nargs="+")
    args = p.parse_args()
    for name in args.name:
        print(json.dumps(summarize(args, name), sort_keys=True))
