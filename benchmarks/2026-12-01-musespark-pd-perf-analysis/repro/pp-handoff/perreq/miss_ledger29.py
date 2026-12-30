"""Account for large uncached visits with or without a preceding PP host eviction.

Use a trusted private TRACES block index as documented in kvcauses. Put
RUN.r28 and ex29-final-events/RUN in the current directory. Optional reference
profiles use the same client key and lengths. No prompt or key is emitted.
The projection from original blocks to replay tokens is approximate. A short
SID and matching length do not establish identity of the entire branch.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from kvcauses import Trace, shared
from paired_recency import history
from turn_eviction import checked, events, prior_rows, routes
from vacancy29 import client_keys, ledger, recover

PAGE = 256
BIG = 65536


def log_rows(path):
    with path.open(errors="replace") as src:
        for line in src:
            if line.startswith("[20") and "[dram-offload-trace]" in line:
                stamp = (
                    datetime.fromisoformat(line[1:20])
                    .replace(tzinfo=timezone.utc)
                    .timestamp()
                )
                yield stamp, dict(re.findall(r"(\w+)=(\S+)", line))


def snapshots(folder):
    [pp] = folder.glob("*prefill*.part")
    latest = defaultdict(float)
    evictions = defaultdict(list)
    pred = None
    free, free_at = None, 0
    last_start, last_release = 0, 0
    for t, z in log_rows(pp):
        ev = z["ev"]
        if "host_free" in z:
            free, free_at = int(z["host_free"]), t
        if ev == "push_begun":
            last_start = t
        if ev == "push_done":
            last_release = t
        if ev in ("push_proposed", "push_begun") or (
            ev == "push_done" and z["stored"] == "1"
        ):
            latest[ev, z["sid"], int(z["len"])] = t
        if ev == "host_evict":
            sid, n, at = z["sid"], int(z["before"]), float(z["at"])
            flags = [
                latest[event, sid, n]
                for event in ("push_proposed", "push_begun", "push_done")
            ]
            evictions[sid, n, z["at"]].append(
                (pred, flags, free, at - free_at, at - last_start, at - last_release)
            )
        else:
            pred = (t, z)
    shard = {}
    pushed = defaultdict(list)
    lost = defaultdict(list)
    for path in folder.glob("*decode*.part"):
        for t, z in log_rows(path):
            if z["ev"] == "store_offer":
                key = z["room"]
                shard[key] = path if key not in shard else None
            if z["ev"] == "store_push":
                if z["result"] == "stored":
                    pushed[path, z["sid"]].append((t, int(z["len"])))
                for piece in z.get("evicted", "-").split(","):
                    if ":" in piece:
                        ident, np = piece.split(":")
                        lost[path, ident].append((t, int(np)))
    return evictions, shard, pushed, lost


def trace_rows(f, m, rooms):
    trace = Trace()
    ids = {}
    owners = defaultdict(set)
    folder = Path("ex29-final-events", f.stem)
    with (folder / "router.log").open(errors="replace") as src:
        for line in src:
            if '"pool":"decode"' in line and '{"room"' in line:
                dec = json.JSONDecoder().raw_decode(line[line.index('{"room"') :])[0]
                if o := rooms[str(dec["room"])].get("store_offer"):
                    owners[o["sid"]].add(dec["key"])
    with f.open() as src:
        for line in src:
            v = json.loads(line)
            d = v["metadata"]
            t = d["request_start_ns"] / 1e9
            if m.get(t) and (o := rooms[str(m[t]["room"])].get("store_offer")):
                owners[o["sid"]].add(d["x_correlation_id"])
            if d.get("was_cancelled"):
                continue
            entry = trace.entry(d)
            if entry and entry.get("h") and entry["in"]:
                hit = (
                    (v.get("metrics") or {}).get("usage_prompt_cache_read_tokens") or {}
                ).get("value") or 0
                ids[t] = entry, hit
    return ids, owners


def aligned(v, turn, hit):
    if not v or not v.get("bootstrap"):
        return False
    o, b, a = [v[k] for k in ("store_offer", "bootstrap", "admit")]
    return (
        o["sid"] == b["sid"] == a["sid"]
        and int(b["prompt"]) == int(a["prompt"]) == turn.prompt
        and o["time"] <= b["time"] <= a["time"] <= turn.end
        and int(a["device"]) + int(a["host"]) == hit
    )


def analyze(run):
    f = Path(run + ".r28")
    folder = Path("ex29-final-events", run)
    a, prev = history(f)
    prior = prior_rows(f)
    rooms, losses, _ = events(folder)
    m = routes(f, folder / "router.log")
    _, excluded = client_keys(f, exclude_collisions=True)
    for t in excluded:
        m.pop(t, None)
    print("profiling rows in ambiguous sessions", sum(q.start in excluded for q in a.values()))
    m.update(recover(f, folder, a, m, rooms, excluded=excluded))
    tab = ledger(a, m, rooms)
    ids, owners = trace_rows(f, m, rooms)
    for t in excluded:
        ids.pop(t, None)
    snap, shard, pushed, lost = snapshots(folder)
    offers = defaultdict(list)
    for key, room in rooms.items():
        if (oo := room.get("store_offer")) and int(oo["offered_pages"]) > 0:
            offers[shard.get(key), oo["sid"]].append(
                (oo["time"], int(oo["offered_pages"]) * PAGE)
            )
    results = {}
    print(run, "n", len(a), "new", sum(x.new for x in a.values()))
    for k, q in a.items():
        dst, r = tab[q.start]
        if not r:
            continue
        o = r["store_offer"]
        sid = o["sid"]
        hit = q.prompt - q.new
        stored = int(o.get("stored_pages", 0)) * PAGE
        offered = int(o["offered_pages"]) * PAGE
        assert offered == int(o.get("resumable_pages", 0)) * PAGE
        prevkey, idle = prev.get(k, (None, 0))
        old = prior.get(prevkey)
        x = results[k] = SimpleNamespace(
            q=q,
            sid=sid,
            room=o["room"],
            prev=prevkey,
            idle=idle,
            offer=o["reason"],
            unused=max(0, offered - hit),
            missing=max(0, stored - max(hit, offered)),
            projected=0,
            conservative=0,
            strict=False,
            same=False,
            seen=False,
            matched=False,
        )
        if not old or q.start not in ids or old.start not in ids:
            continue
        d, _ = ids[q.start]
        e, prior_hit = ids[old.start]
        common = shared(d["h"], e["h"]) * 64
        x.projected = max(0, min(q.prompt, int(common * q.prompt / d["in"])) - hit)
        x.conservative = max(
            0,
            min(
                q.prompt,
                old.prompt,
                int(common * min(q.prompt / d["in"], old.prompt / e["in"])),
            )
            - hit,
        )
        if x.projected < BIG:
            continue
        pair = checked(m, rooms, old, PAGE)
        if not pair or pair[1]["store_offer"]["sid"] != sid:
            continue
        p = pair[1]
        old_shard = shard.get(p["store_offer"]["room"])
        curr_shard = shard.get(o["room"])
        if not old_shard or not curr_shard:
            continue
        x.same = curr_shard == old_shard
        assert x.same == (dst == pair[0])
        start = p["admit"]["time"]
        before = (old.prompt - 1) // PAGE * PAGE
        ev = [z for z in losses[sid, before] if start <= float(z["at"]) < o["time"]]
        if len(ev) != 1:
            continue
        z = ev[0]
        ss = snap[sid, before, z["at"]]
        if len(ss) != 1:
            continue
        x.matched = True
        pred, flags, x.free, x.free_age, x.last_started, x.last_released = ss[0]
        t = float(z["at"])
        x.prev_offer = p["store_offer"]["time"]
        x.evicted = t
        x.pre = t - start
        x.post = q.start - t
        x.prev_event = pred[1]["ev"] if pred else "none"
        x.near_pull = bool(
            pred and t - pred[0] < 1 and pred[1].get("decision") == "pull"
        )
        x.before = before
        x.length = int(z["stored_len"])
        x.seen = x.length >= before
        x.tracked = int(z["tracked"])
        x.n = int(z["pushes_inflight"])
        x.proposed, x.begun, x.saved = (s >= start for s in flags)
        x.exact = any(u < o["time"] and n == before for u, n in pushed[curr_shard, sid])
        x.last_write = max(
            (u for u, n in pushed[curr_shard, sid] if u < o["time"]), default=0
        )
        x.later_eviction = bool(
            x.last_write
            and any(x.last_write < u < o["time"] for u, n in lost[curr_shard, sid])
        )
        stop = o["time"]
        x.first_loss = min(
            (u for u, n in lost[curr_shard, sid] if x.last_write < u < stop),
            default=stop,
        )
        x.latest_len = max(
            (n for u, n in pushed[curr_shard, sid] if u == x.last_write), default=0
        )
        x.offered = max(
            (n for u, n in offers[curr_shard, sid] if x.last_write < u < x.first_loss),
            default=0,
        )
        x.recency = max(
            (u for u, n in offers[curr_shard, sid] if x.last_write < u < x.first_loss),
            default=0,
        )
        x.owners = len(owners[sid])
        x.strict = (
            x.owners == 1
            and prevkey[2] == k[2]
            and aligned(r, q, hit)
            and aligned(p, old, prior_hit)
            and x.conservative >= BIG
            and before >= BIG
            and start + 1 <= t < q.start
        )
    return results


def stats(label, rows):
    print(
        label,
        len(rows),
        "fresh",
        sum(x.q.new for x in rows),
        "projected",
        sum(x.projected for x in rows),
    )
    if not rows:
        return
    print(
        "  n in flight",
        dict(sorted(Counter(x.n for x in rows).items())),
        "tracked,proposed,begun,done,exact",
        *[
            sum(getattr(x, f) for x in rows)
            for f in ("tracked", "proposed", "begun", "saved", "exact")
        ],
    )
    print(
        "  offer",
        dict(Counter(x.offer for x in rows)),
        "older write",
        sum(bool(x.last_write) for x in rows),
        "then eviction",
        sum(x.later_eviction for x in rows),
    )
    print(
        "  median since admit / before return",
        *[round(median(getattr(x, f) for x in rows), 2) for f in ("pre", "post")],
        "prev",
        dict(Counter(x.prev_event for x in rows)),
        "near pull",
        sum(x.near_pull for x in rows),
    )


def report(results):
    allrows = list(results.values())
    large = [x for x in allrows if x.q.new >= BIG]
    visits = [x for x in large if x.projected >= BIG]
    print(
        "joined",
        len(allrows),
        "offer above hit",
        sum(x.unused for x in allrows),
        "full beyond window and hit",
        sum(x.missing for x in allrows),
    )
    print(
        "large",
        len(large),
        "visits",
        len(visits),
        "conservative",
        sum(x.conservative >= BIG for x in visits),
        "age>=120",
        sum(x.idle >= 120 for x in visits),
        "same",
        sum(x.same for x in visits),
    )
    print(
        "one eviction",
        sum(x.matched for x in visits),
        "same and stored",
        sum(x.matched and x.seen and x.same for x in visits),
    )
    missing = [x for x in visits if x.matched and not x.seen and x.same]
    stats("same short", missing)
    strict = [x for x in missing if x.strict]
    stats("strict short", strict)
    stats("strict not stored", [x for x in strict if x.offer == "not_stored"])
    stats(
        "strict open no nomination", [x for x in strict if not x.proposed and x.n < 4]
    )
    stats("strict full or busy", [x for x in strict if x.n >= 4 or x.proposed])
    stats(
        "strict prior",
        [x for x in visits if x.matched and x.seen and x.same and x.strict],
    )

    at_risk = [x for x in strict if x.offer == "not_stored" and x.later_eviction]
    for threshold in (1, 65536, 131072):
        arms = [x for x in at_risk if x.offered >= threshold]
        if not arms:
            continue
        print(
            "observed D offer",
            threshold,
            "rows",
            len(arms),
            "matches last write length",
            sum(x.latest_len == x.offered for x in arms),
            "fresh",
            sum(x.q.new for x in arms),
            "potential",
            sum(min(x.offered, x.conservative) for x in arms),
            "D evicted before P",
            sum(x.first_loss + 1 <= x.evicted for x in arms),
            "D evicted before preceding visit",
            sum(x.first_loss + 1 <= x.prev_offer for x in arms),
            "median D loss-age",
            round(median(x.first_loss - x.recency for x in arms), 1),
            "median D loss to return",
            round(median(x.q.start - x.first_loss for x in arms), 1),
        )


def compare(results, ref, *, exact):
    other, prev = history(Path(ref + ".r28"))
    paired = [
        (x, other[k], prev.get(k, (None, 0))[0] == x.prev)
        for k, x in results.items()
        if k in other
        and other[k].output == x.q.output
        and (not exact or x.q.prompt == other[k].prompt)
    ]
    print(
        ref,
        "exact" if exact else "output",
        "matched",
        len(paired),
        "fresh difference",
        sum(x.q.new - r.new for x, r, _ in paired),
    )
    for label, filter_fn in [
        (">=64K extra", lambda x, r: x.q.new - r.new >= BIG),
        ("repeat", lambda x, r: x.projected >= BIG),
        ("repeat same short", lambda x, r: x.matched and not x.seen and x.same),
        ("strict short", lambda x, r: x.strict and x.same and not x.seen),
    ]:
        v = [(x.q.new - r.new, pr) for x, r, pr in paired if filter_fn(x, r)]
        dp = sum(abs(x.q.prompt - r.prompt) for x, r, pr in paired if filter_fn(x, r))
        print(
            " ",
            label,
            len(v),
            "abs prompt delta",
            dp,
            "sum",
            sum(d for d, pr in v),
            "gain>=64k",
            sum(d >= BIG for d, pr in v),
            "equal predecessors",
            sum(pr for d, pr in v),
            "gain>=64k same predecessor",
            sum(pr and d >= BIG for d, pr in v),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--reference", action="append", default=[])
    args = parser.parse_args()
    rows = analyze(args.run)
    report(rows)
    for ref in args.reference:
        for exact in (True, False):
            compare(rows, ref, exact=exact)
