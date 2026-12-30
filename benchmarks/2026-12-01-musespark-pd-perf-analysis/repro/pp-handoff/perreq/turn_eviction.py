"""Link a client's excess uncached tokens to prior PP host evictions.

Pass the desired launch window in seconds, reference profile, candidate
profile, trace directory. Add --include-unrated to keep turns without
a measurable client rate in KV statistics. Percentiles require rated turns.
The private directory contains router.log and
stage-zero / rank-zero *-prefill-*.part and *-decode-N-*.part event logs.
The client key is the one in target_mix. Join to the router only on
complete, nonoverlapping correlation streams with equal record counts.
Confirm both prompt boundaries. The short prefix hash in the server trace
can span forks, so match the exact aligned prior length and time as well.
An eviction at that length alone does not establish a reusable prefix.
"""

from collections import defaultdict, Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics
import sys

from paired_recency import history
from target_mix import p90


def routes(path, log):
    keys = defaultdict(list)
    with path.open() as lines:
        for line in lines:
            d = json.loads(line)["metadata"]
            keys[d["x_correlation_id"]].append(
                (d["request_start_ns"], d["request_end_ns"])
            )
    decisions = defaultdict(list)
    with log.open(errors="replace") as src:
        decoder = json.JSONDecoder()
        for line in src:
            if '"pool":"decode"' in line and '{"room"' in line:
                decision = decoder.raw_decode(line[line.index('{"room"') :])[0]
                decisions[decision["key"]].append(decision)
    mapping = {}
    for key, session in keys.items():
        dd = decisions[key]
        session.sort()
        if len(dd) != len(session) or any(
            x[1] > y[0] for x, y in zip(session, session[1:])
        ):
            continue
        for (start, _), d in zip(session, dd):
            ns = start / 1e9
            mapping[ns] = d if ns not in mapping else None
    return mapping


def events(folder):
    room = defaultdict(dict)
    lost = defaultdict(list)
    pulls = []
    for path in sorted(folder.glob("*.part")):
        with path.open(errors="replace") as lines:
            for line in lines:
                if not line.startswith("[20") or "[dram-offload-trace]" not in line:
                    continue
                m = dict(re.findall(r"(\w+)=(\S+)", line))
                stamp = (
                    datetime.fromisoformat(line[1:20])
                    .replace(tzinfo=timezone.utc)
                    .timestamp()
                )
                ev = m.get("ev")
                if ev == "host_evict":
                    lost[m["sid"], int(m["before"])].append(m)
                if ev == "recall_decision" and m["decision"] == "pull":
                    # SP+EP records the starting page without the PP budget.
                    # Preserve the recall and mark its in-flight count unknown.
                    inflight = m.get("inflight_pages")
                    pulls.append(
                        (stamp, int(m["pages"]), None if inflight is None else int(inflight))
                    )
                if "room" in m:
                    r = room[str(m["room"])]
                    m["time"] = stamp
                    r[ev] = m if ev not in r else None
    return room, lost, pulls


def checked(mapping, rooms, turn, page):
    d = mapping.get(turn.start)
    if d is None:
        return
    room = rooms[str(d["room"])]
    o = room.get("store_offer")
    a = room.get("admit")
    if not o or not a or int(a["prompt"]) != turn.prompt:
        return
    if int(o["prompt"]) not in (turn.prompt, (turn.prompt - 1) // page * page):
        return
    if not turn.start - 2 <= o["time"] <= turn.end + 1:
        return
    return d["decision"], room


def prior_rows(profile):
    out = {}
    with profile.open() as lines:
        for line in lines:
            v = json.loads(line)
            d = v["metadata"]
            key = tuple(
                d[k]
                for k in (
                    "conversation_id",
                    "turn_index",
                    "source_trace_id",
                    "source_outer_idx",
                    "agent_depth",
                )
            )
            if d.get("was_cancelled"):
                continue
            p = (v.get("metrics") or {}).get("input_sequence_length") or {}
            if not p.get("value"):
                continue
            from types import SimpleNamespace

            out[key] = SimpleNamespace(
                prompt=p["value"],
                start=d["request_start_ns"] / 1e9,
                end=d["request_end_ns"] / 1e9,
                phase=d["benchmark_phase"],
            )
    return out


def examine(
    width,
    reference,
    candidate,
    folder,
    threshold=65536,
    page=256,
    *,
    include_unrated=False,
):
    ref, rr = history(reference)
    cand, rc = history(candidate)
    mapping = routes(candidate, folder / "router.log")
    prior = prior_rows(candidate)
    rooms, losses, pulls = events(folder)
    common = set(ref) & set(cand)
    a = min(v.start for v in ref.values())
    b = min(v.start for v in cand.values())
    paired = [
        k
        for k in common
        if ref[k].start < a + width
        and cand[k].start < b + width
        and ref[k].output == cand[k].output
    ]

    def delta(k):
        return cand[k].new - ref[k].new

    print("equal output, all excess", len(paired), sum(map(delta, paired)))
    rated = [k for k in paired if ref[k].rate > 0 and cand[k].rate > 0]
    print("rated, excess", len(rated), sum(map(delta, rated)))
    if not include_unrated:
        paired = rated
    large = [k for k in paired if delta(k) >= threshold]
    print("large, excess", len(large), sum(map(delta, large)))
    if not large:
        return
    print(
        "large reference / candidate mean TTFT",
        *(round(statistics.fmean(c[k].ttft for k in large), 3) for c in (ref, cand)),
    )
    excluded = set(large)
    keep = [k for k in rated if k not in excluded]
    for label, group in (("reference", ref), ("candidate", cand)):
        print(
            label,
            "all profile new, matched new, large new, large TTFT sum",
            sum(v.new for v in group.values()),
            sum(group[k].new for k in paired),
            sum(group[k].new for k in large),
            round(sum(group[k].ttft for k in large), 3),
        )
        if len(keep) > 1:
            print(
                label,
                "others, TTFT, P90 before / after excluding large",
                len(keep),
                round(statistics.fmean(group[k].ttft for k in keep), 4),
                round(p90([group[k] for k in rated]), 3),
                round(p90([group[k] for k in keep]), 3),
            )
    count = Counter()
    breakdown = {}
    for k in sorted(large, key=delta, reverse=True):
        if k not in rr or k not in rc or rr[k][0] != rc[k][0]:
            count["different or missing predecessor"] += 1
            continue
        old = prior.get(rc[k][0])
        now = cand[k]
        cur = checked(mapping, rooms, now, page)
        prev = checked(mapping, rooms, old, page) if old else None
        if not cur or not prev:
            count["unmatched"] += 1
            continue
        addr, rec = cur
        o = rec["store_offer"]
        before = (old.prompt - 1) // page * page
        if o["sid"] != prev[1]["store_offer"]["sid"]:
            count["different branch"] += 1
            continue
        count[old.phase, addr == prev[0], o["reason"]] += 1
        ev = [
            u
            for u in losses[o["sid"], before]
            if prev[1]["admit"]["time"] <= float(u["at"]) < o["time"]
        ]
        print(
            "extra, prior pages, matched ref tokens, current device and host, idle",
            delta(k),
            before // page,
            ref[k].prompt - ref[k].new,
            rec["admit"]["device"],
            rec["admit"]["host"],
            round(rc[k][1], 2),
        )
        if len(ev) == 1:
            u = ev[0]
            t = float(u["at"])
            category = (
                addr == prev[0],
                int(u["stored_len"]) >= before,
                int(u["pushes_inflight"]) >= 4,
            )
            group = breakdown.setdefault(category, Counter())
            group["turns"] += 1
            group["tokens"] += delta(k)
            group["time"] += now.ttft - ref[k].ttft
            print(
                "eviction UTC, lead s, retained, stored, pushes, pinned, nearby pull pages (start,inflight)",
                datetime.fromtimestamp(t, timezone.utc).strftime("%H:%M:%S.%f")[:12],
                round(now.start - t, 3),
                u["after"],
                u["stored_len"],
                u["pushes_inflight"],
                u["pinned"],
                [(p, f) for s, p, f in pulls if t - 2 < s <= t],
            )
        else:
            print("eviction candidates", len(ev))
    print("prior phase, same decoder, offer status", dict(count))
    for key, group in sorted(breakdown.items()):
        print(
            "same D, prior stored, >=4 writes, requests, extra fresh, extra TTFT s",
            *map(int, key),
            group["turns"],
            group["tokens"],
            round(group["time"], 3),
        )


if __name__ == "__main__":
    if len(sys.argv) < 5 or sys.argv[5:] not in ([], ["--include-unrated"]):
        raise SystemExit(
            "Usage: turn_eviction.py SECONDS REF CANDIDATE EVENTS [--include-unrated]"
        )
    examine(
        float(sys.argv[1]),
        *(Path(x) for x in sys.argv[2:5]),
        include_unrated=len(sys.argv) == 6,
    )
