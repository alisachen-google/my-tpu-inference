"""Join first prefill checkpoints to AgentX turns without exposing prompts or ids.
In admission order, sum the latest prompt sizes of distinct other correlation
keys since the previous admission of this one. This is a proxy for FULL
pressure, not allocated pages, and includes work running during generation.
"""

import collections as c
import datetime as dt
import gzip
import json
import os
import re
import sys
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Arm:
    start: float
    stop: float
    pool: int
    rows: list

    def common(self):
        return {r["key"]: r for r in self.rows if r["measure"]}


def trace(n):
    path = Path("perreq", n + ".jsonl")
    (router,) = (Path(os.environ["PP_ARCHIVE"]) / n).glob("**/router.log")
    clients = c.defaultdict(list)
    begin = 1e20
    end = 0
    for ln in path.open():
        z = json.loads(ln)
        m = z["metadata"]
        v = z["metrics"]
        tk = lambda k: int((v.get(k) or {}).get("value") or 0)
        a = m["request_start_ns"] / 1e9
        b = m["request_end_ns"] / 1e9
        key = tuple(
            m[k]
            for k in (
                "conversation_id",
                "turn_index",
                "source_trace_id",
                "source_outer_idx",
                "agent_depth",
            )
        )
        timed = m["benchmark_phase"] == "profiling" and not m.get("was_cancelled")
        if timed:
            begin = min(a, begin)
            end = max(end, b)
        clients[m["x_correlation_id"]].append(
            dict(
                key=key,
                t0=a,
                t1=b,
                measure=timed,
                prompt=tk("usage_prompt_tokens") or tk("input_sequence_length"),
                out=tk("output_sequence_length"),
            )
        )
    routes = c.defaultdict(list)
    for ln in router.open(errors="replace"):
        if '"pool":"prefill"' in ln and '{"room"' in ln:
            row = json.JSONDecoder().raw_decode(ln[ln.index('{"room"') :])[0]
            routes[row["key"]].append(str(row["room"]))
    rooms = {}
    counts = c.Counter()
    for ix, (corr, seq) in enumerate(clients.items()):
        seq.sort(key=lambda r: r["t0"])
        if (
            not corr
            or len(routes[corr]) != len(seq)
            or any(a["t1"] > b["t0"] for a, b in zip(seq, seq[1:]))
        ):
            counts["omitted_key"] += len(seq)
            continue
        for k, (r, room) in enumerate(zip(seq, routes[corr])):
            assert room not in rooms
            rooms[room] = r
            r.update(corr=ix, turn=k)
    # Keep unpaired router keys in intervening demand. They never enter paired outcomes.
    extras = {
        room: -1 - i
        for i, ids in enumerate(routes.values())
        for room in ids
        if room not in rooms
    }
    rows = []
    pending = {}
    seen = set()
    by_key = c.OrderedDict()
    tag = " TP0 EP0 " if "spep" in n else " PP0 "
    pool = int(
        json.loads(Path("stall", n + ".prefill.kv.json").read_text())["totals"]["pool"]
    )
    for ln in gzip.open(Path("stall", n + ".prefill.gz"), "rt", errors="ignore"):
        if (
            tag not in ln[:60]
            or "[dram-offload-trace]" not in ln
            or ("ev=bootstrap " not in ln and "ev=admit " not in ln)
        ):
            continue
        evt = dict(re.findall(r"(\w+)=(\S+)", ln))
        room = evt["room"]
        if evt["ev"] == "bootstrap":
            pending[room] = evt
            continue
        if room not in rooms:
            counts["no_client"] += 1
            if room in extras:
                k = extras[room]
                by_key[k] = dict(prompt=int(evt["prompt"]))
                by_key.move_to_end(k)
            else:
                counts["missing_route"] += 1
            continue
        now = dt.datetime.fromisoformat(ln[1:20] + "+00:00").timestamp()
        r = rooms[room]
        boot = pending.pop(room, None)
        if (
            room in seen
            or not boot
            or evt["sid"] != boot["sid"]
            or evt["prompt"] != boot["prompt"]
            or boot["device"] == "-"
        ):
            counts["no_boot"] += 1
            continue
        if int(evt["prompt"]) != r["prompt"]:
            counts["prompt"] += 1
            continue
        if not (r["t0"] - 1.1 <= now <= r["t1"] + 1):
            counts["clock"] += 1
            continue
        seen.add(room)
        r.update(
            d=int(evt["device"]),
            h=int(evt["host"]),
            bd=int(boot["device"]),
            bh=int(boot["host"]),
            stamp=now,
        )
        prev = by_key.get(r["corr"])
        if prev and prev["turn"] == r["turn"] - 1:
            intervening = 0
            for other in reversed(by_key):
                if other == r["corr"]:
                    break
                intervening += by_key[other]["prompt"]
            r["dist"] = intervening + prev["prompt"]
            r["before"] = prev["key"]
            r["delay"] = r["t0"] - prev["t1"]
        by_key[r["corr"]] = r
        by_key.move_to_end(r["corr"])
        rows.append(r)
    print(
        n,
        "admits",
        len(rows),
        "timed",
        sum(r["measure"] for r in rows),
        "prior",
        sum("dist" in r and r["measure"] for r in rows),
        "pool",
        pool,
        dict(counts),
    )
    assert len(rows) > 0.99 * len(rooms) and len(rooms) > 0.90 * sum(
        map(len, clients.values())
    )
    return Arm(begin, end, pool, rows)


def measure(x):
    q = [r for r in x.rows if r["measure"] and "dist" in r]
    bands = [0, 2500000, 3500000, 4036096, 5000000, 6179584, 8500000]
    for i, v in enumerate(bands):
        g = [r for r in q if bisect_right(bands, r["dist"]) == i + 1]
        if g:
            total = sum(r["d"] + r["h"] for r in g)
            print(
                v,
                len(g),
                "hits_M",
                round(total / 1e6, 2),
                "device%",
                round(100 * sum(r["d"] for r in g) / max(total, 1), 2),
                "host_M",
                round(sum(r["h"] for r in g) / 1e6, 2),
            )


def paired(x, y):
    lo = max(x.start, y.start)
    hi = min(x.stop, y.stop)
    a = x.common()
    b = y.common()
    groups = c.defaultdict(list)
    t = 0
    for key in a.keys() & b.keys():
        u, v = a[key], b[key]
        if min(u["t0"], v["t0"]) < lo or max(u["t1"], v["t1"]) > hi:
            continue
        if (
            u["prompt"] != v["prompt"]
            or u["out"] != v["out"]
            or u["d"] + u["h"] != v["d"] + v["h"]
        ):
            continue
        t += 1
        if not "before" in u or u["before"] != v.get("before"):
            continue
        dist1, dist2 = u["dist"], v["dist"]
        bucket = (
            "low"
            if max(dist1, dist2) <= x.pool
            else "mid"
            if min(dist1, dist2) > x.pool and max(dist1, dist2) <= y.pool
            else "high"
            if min(dist1, dist2) > y.pool
            else "split"
        )
        for k in [
            bucket,
            "all",
            "hot" if u["dist"] <= x.pool and v["dist"] <= y.pool else "beyond",
        ]:
            groups[k].append(
                (u["h"], v["h"], u["d"], v["d"], u["bd"], v["bd"], u["bh"], v["bh"])
            )
    print("paired", round(hi - lo, 3), t)
    print(
        "sums in order: A/B admitted host, A/B admitted device, A/B bootstrap device, A/B bootstrap host"
    )
    for k, g in sorted(groups.items()):
        s = list(map(sum, zip(*g)))
        print(
            k,
            len(g),
            "diff",
            s[0] - s[1],
            "sums",
            *s,
            "A-higher-host",
            sum(a > b for a, b, *_ in g),
            "reverse",
            sum(a < b for a, b, *_ in g),
        )


if __name__ == "__main__":
    x = trace(sys.argv[1])
    measure(x)
    if len(sys.argv) > 2:
        y = trace(sys.argv[2])
        measure(y)
        paired(x, y)
