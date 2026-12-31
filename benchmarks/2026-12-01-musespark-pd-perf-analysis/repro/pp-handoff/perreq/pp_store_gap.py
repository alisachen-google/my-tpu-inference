"""Bound the prefix opportunity in long PP8 misses using stage and route traces.

Use the opportunity groups for diagnosis only. A 1,024-token sid is neither
an exact session ID nor proof of a common prefix beyond those leading tokens.
No payload, IDs or routing addresses are printed.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re

PATTERN = re.compile(
    r"^\[(?P<clock>[\d-]+ [\d:]+) (?P<rank>\w+) PID\d+\] \[dram-offload-trace\] ev=(?P<event>\w+) (?P<fields>.*)"
)
PAGE = 256


def events(path, rank):
    with path.open(errors="replace") as f:
        for line in f:
            m = PATTERN.match(line)
            if not m or m["rank"] != rank:
                continue
            fields = dict(x.split("=", 1) for x in m["fields"].split() if "=" in x)
            t = int(
                datetime.fromisoformat(m["clock"])
                .replace(tzinfo=timezone.utc)
                .timestamp()
            )
            yield t, m["event"], fields


def records(path):
    decoder = json.JSONDecoder()
    result = {}
    with path.open(errors="replace") as f:
        for line in f:
            if '"pool":"decode"' not in line or '{"room"' not in line:
                continue
            v = decoder.raw_decode(line[line.index('{"room"') :])[0]
            room = str(v["room"])
            if room in result:
                raise ValueError("room reused by router")
            v["routed"] = (
                datetime.strptime(line[1:24], "%Y-%m-%d %H:%M:%S,%f")
                .replace(tzinfo=timezone.utc)
                .timestamp()
            )
            result[room] = v
    return result


def load(name, path):
    root = Path("stall")
    p = list(events(root / (name + ".p.live.txt"), "PP0"))
    t0, t1 = (root / (name + ".collect.txt")).read_text().split()[2:5:2]
    start0 = datetime.fromtimestamp(min(t for t, e, f in p), timezone.utc)
    offset = int(start0.replace(hour=0, minute=0, second=0).timestamp())

    def sec(x):
        return sum(u * int(v) for u, v in zip((3600, 60, 1), x.split(":"), strict=True))

    a, b = offset + sec(t0), offset + sec(t1)
    if a < start0.timestamp():
        a += 86400
    if b < a:
        b += 86400
    if b <= a or b - a > 86400:
        raise ValueError("unexpected window")
    dpaths = sorted(root.glob(name + ".d*.live.txt"))
    if len(dpaths) != 2:
        raise ValueError("expected two decode replicas")
    pushes = defaultdict(list)
    drops = defaultdict(list)
    offers = {}
    for i, d in enumerate(dpaths):
        for t, e, f in events(d, "TP0"):
            if e == "store_offer":
                room = f["room"]
                if room not in offers:
                    offers[room] = (t, i, f)
            if e != "store_push":
                continue
            if f["result"] == "stored":
                pushes[f["sid"]].append((t, i, f))
            for parts in f.get("evicted", "-").split(","):
                if ":" in parts:
                    sid, k = parts.split(":")
                    drops[sid].append((t, i, int(k)))
    router = records(path)
    return p, pushes, drops, offers, router, a, b


def scan(p, pushes, drops, offers, router, a, b, threshold):
    """Narrow the two large-miss categories using additional production events."""
    if threshold < 0:
        raise ValueError("negative threshold")
    histories = defaultdict(list)
    out = []
    first = Counter()
    stages = {}
    seen = set()
    for t, event, row in sorted(p, key=lambda r: r[0]):
        if event != "admit":
            continue
        sid = row["sid"]
        room = row["room"]
        if room in seen:
            raise ValueError("duplicate admission")
        seen.add(room)
        length = int(row["prompt"])
        found = int(row["device"]) + int(row["host"])
        if found > length or found < 0:
            raise ValueError("invalid prefix coverage")
        hist = histories[sid]
        known = max([f[0] for f in hist] or [0])
        route = router.get(room, {})
        key = route.get("key")
        offered = offers.get(room)
        if offered:
            when, d, info = offered
            if min(length, int(info["prompt"])) >= 1024 and info["sid"] != sid:
                raise ValueError("different prefix")
            if route:
                match = stages.setdefault(route["decision"], d)
                if match != d:
                    raise ValueError("routing disagreement")
        if a <= t <= b:
            first["requests"] += 1
            first["fresh"] += length - found
        if (
            a <= t <= b
            and length - found > threshold
            and min(length, known) - found > threshold
            and offered
        ):
            eligible = sorted(
                ((s, j, u) for s, j, u in pushes[sid] if s <= t), key=lambda v: v[:2]
            )
            where = [x for x in eligible if x[1] == d]
            if int(info["offered_pages"]) * PAGE > found + threshold:
                cat = "offered"
            elif info.get("reason") == "window_missing":
                cat = "window"
            elif not eligible:
                cat = "never"
            elif not where:
                cat = "other"
            else:
                cat = "same"
            cell = dict(
                cat=cat,
                missing=length - found,
                held=int(info.get("stored_pages", 0)) * PAGE,
                policy=route.get("policy", "missing"),
                prev=any(x[1] == key and key for x in hist),
            )
            cell["extra_full"] = max(0, min(length, cell["held"]) - found)
            if cat == "other":
                last, j, push = eligible[-1]
                cell.update(
                    windows=int(push.get("windows", 0)),
                    age=when - last,
                    removed=sum(
                        k * PAGE
                        for ts, di, k in drops[sid]
                        if di == j and last < ts <= when
                    ),
                    tie=any(di == j and ts in (last, when) for ts, di, k in drops[sid]),
                )
                old = [
                    u for u in hist if u[1] == key and key and u[2] == j and u[3] < last
                ]
                # Require a prior admission to this worker for the same routing key.
                # Later unlabelled evictions and branching can still invalidate it.
                cell["backed"] = max(
                    0,
                    min(length, int(push["len"]), max((u[0] for u in old), default=0))
                    - found,
                )
                cell["still"] = bool(
                    old
                    and not cell["tie"]
                    and not cell["removed"]
                    and cell["age"] > 0
                    and cell["windows"] > 0
                )
                cell["backed"] = cell["backed"] if cell["still"] else 0
            cell["room"] = room
            out.append(cell)
        hist.append((length, key, offered[1] if offered else None, t))
    return out, first


def estimate(p, router, a, b, rows):
    """One-decision sensitivity at the original gate and 180 s half-life.

    Use actual admission lengths as a proxy for the router estimate. Do not
    use this estimate with other load units, thresholds or session settings.
    """
    by_room = {f["room"]: int(f["prompt"]) for t, e, f in p if e == "admit"}
    history = {}
    result = Counter()
    changes = set()
    for room, r in sorted(router.items(), key=lambda it: it[1]["routed"]):
        ts = r["routed"]
        length = by_room.get(room)
        key = r["key"]
        prev = history.get(key)
        if length and key:
            history[key] = (ts, r["decision"], length)
        if (
            not a <= ts <= b
            or not length
            or not key
            or r.get("rejection") != "primary:load"
        ):
            continue
        result["moves"] += 1
        if not prev or r["load_name"] != "decode_resident_kv":
            continue
        start, pin, size = prev
        refs = dict(r["sampled_references"])
        if len(refs) != 2 or pin not in refs or pin == r["decision"]:
            continue
        own, other = refs[pin], refs[r["decision"]]
        hit = min(length, size * 2 ** (-(ts - start) / 180.0))
        result["usable"] += 1
        result["sent"] += length
        # Charge the peer the estimated extra incoming payload. Hold both
        # sampled loads fixed. Do not simulate a different future queue.
        if own < 500000 + other + hit or own <= 1.25 * (other + hit):
            changes.add(room)
            result["change"] += 1
            result["tokens"] += length
    for x in rows:
        if x["room"] in changes:
            result["hit_" + x["cat"]] += 1
            result["hit_backed"] += x.get("backed", 0)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--threshold", type=int, default=50000)
    args = ap.parse_args()
    for n in args.jobs:
        (p,) = list((args.base / n).rglob("router.log"))
        data = load(n, p)
        rows, first = scan(*data, args.threshold)
        summary = estimate(data[0], data[4], data[5], data[6], rows)
        for x in rows:
            if x["cat"] not in ("window", "other"):
                continue
            cat = x["cat"]
            first[cat] += 1
            first[cat + "_missing"] += x["missing"]
            first[cat + "_repeated"] += x["prev"]
            if cat == "other":
                first["candidate"] += x["still"]
                first["candidate_tokens"] += x["backed"]
                first["direct"] += x["still"] and x["policy"] == "fallback_overloaded"
                if x["still"] and x["policy"] == "fallback_overloaded":
                    first["direct_tokens"] += x["backed"]
            else:
                first["deeper"] += x["extra_full"] > 0
                first["full_tokens"] += x["extra_full"]
                first["full_big"] += x["extra_full"] > args.threshold
        print(n, json.dumps(dict(first + summary)))


if __name__ == "__main__":
    main()
