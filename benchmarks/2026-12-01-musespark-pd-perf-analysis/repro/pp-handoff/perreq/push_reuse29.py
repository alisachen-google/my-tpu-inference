"""Measure missed reuse following observed PP host evictions, including warmup.

For repeated appearances of a turn, compare its cached length to the best
observed with the same preceding turn, output and similar prompt length.
This is optimistic, descriptive and order dependent. An eviction must match
the last branch and aligned length and fall between the two admissions.
Only print counts, excess tokens and wait aggregates.
"""

import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean, median

from paired_recency import history
from turn_eviction import checked, events, prior_rows, routes


def pressure(folder):
    (path,) = folder.glob("*prefill*.part")
    last_full_release = None
    invalid_at = None
    inflight = set()
    failed = 0
    samples = []
    proposed = defaultdict(list)
    reads = []
    live = []
    active_read = None
    preceding = {}
    counts = Counter()
    with path.open(errors="replace") as lines:
        for line in lines:
            if (
                not line.startswith("[20")
                or " PP0 " not in line[:60]
                or "[dram-offload-trace]" not in line
            ):
                continue
            m = dict(re.findall(r"(\w+)=(\S+)", line))
            ev = m.get("ev")
            if ev == "host_evict" and active_read is not None:
                preceding[m["sid"], m["before"], m["at"]] = active_read
            elif ev != "host_evict":
                active_read = None
            if ev not in (
                "push_begun",
                "push_done",
                "host_evict",
                "push_proposed",
                "recall_decision",
            ):
                continue
            t = int(
                datetime.fromisoformat(line[1:20])
                .replace(tzinfo=timezone.utc)
                .timestamp()
            )
            if ev == "push_proposed":
                proposed[m["sid"], int(m["len"])].append(t)
            if ev == "recall_decision" and m["decision"] == "pull":
                pages, live_pages = int(m["pages"]), int(m["inflight_pages"])
                active_read = (t, pages, live_pages)
                counts["pulls"] += 1
                if len(inflight) == 4 and not failed:
                    counts["full"] += 1
                    if live_pages:
                        counts["multi"] += 1
                        if pages + live_pages > 4096:
                            counts["over"] += 1
                reads.append((t, pages + live_pages))
            if ev == "push_done":
                if len(inflight) == 4:
                    last_full_release = t
                if m["seq"] not in inflight:
                    failed += 1
                inflight.discard(m["seq"])
            elif ev == "push_begun":
                inflight.add(m["seq"])
                if last_full_release is not None and not failed:
                    samples.append(t - last_full_release)
                    last_full_release = None
            elif ev == "host_evict":
                if int(m["tracked"]) and int(m["stored_len"]) < int(m["before"]):
                    live.append(
                        (
                            m["at"],
                            last_full_release is not None
                            and 0 <= t - last_full_release <= 2,
                        )
                    )
            if "pushes_inflight" in m and int(m["pushes_inflight"]) != len(inflight):
                failed += 1
            if failed and invalid_at is None:
                invalid_at = t
    return dict(live), invalid_at, samples, proposed, reads, preceding, counts


def analyze(root, names):
    profiles = {}
    best = defaultdict(list)
    for name in names:
        path = root / (name + ".r28")
        cur, prior = history(path)
        for k, (prev, _) in prior.items():
            r = cur[k]
            best[k, prev, r.output].append((name, r.prompt, r.prompt - r.new))
        profiles[name] = cur, prior
    allrows = []
    decisions = defaultdict(list)
    fresh = 0
    direct = defaultdict(list)
    adjacent = defaultdict(list)
    for name, (cur, prior) in profiles.items():
        path = root / (name + ".r28")
        folder = root / "ex29-final-events" / name
        mapping = routes(path, folder / "router.log")
        reqs = prior_rows(path)
        rooms, evictions, _ = events(folder)
        between, invalid_at, samples, proposed, reads, preceding, counts = pressure(
            folder
        )
        trace = Counter()
        start = min(r.start for r in cur.values())
        fresh += sum(r.new for r in cur.values())
        resets = Counter()
        for k, (prev, age) in prior.items():
            r = cur[k]
            choices = [
                z
                for other, p, z in best[k, prev, r.output]
                if other != name and abs(p - r.prompt) <= 256
            ]
            if not choices:
                continue
            delta = max(choices) - (r.prompt - r.new)
            trace["all"] += 1
            if delta < 65536:
                continue
            old = reqs.get(prev)
            curr = checked(mapping, rooms, r, 256)
            prevrow = checked(mapping, rooms, old, 256) if old else None
            trace["large"] += 1
            tag = "unmatched"
            if curr and prevrow:
                offer = curr[1]["store_offer"]
                previous = prevrow[1]["store_offer"]
                prefix = (old.prompt - 1) // 256 * 256
                resets[offer["reason"]] += 1
                if offer["sid"] != previous["sid"]:
                    tag = "other branch"
                elif curr[0] != prevrow[0]:
                    tag = "moved"
                else:
                    losses = [
                        e
                        for e in evictions[offer["sid"], prefix]
                        if prevrow[1]["admit"]["time"] <= float(e["at"]) < offer["time"]
                    ]
                    if len(losses) != 1:
                        tag = "other length or unknown"
                    else:
                        e = losses[0]
                        if int(e["stored_len"]) >= prefix:
                            tag = "already stored"
                        elif int(e["pushes_inflight"]) >= 4:
                            tag = "full"
                        elif invalid_at is not None and float(e["at"]) >= invalid_at:
                            tag = "incomplete"
                        elif between.get(e["at"]):
                            tag = "between"
                        else:
                            tag = "other unbacked"
                        if tag in ["full", "between", "other unbacked", "incomplete"]:
                            at = float(e["at"])
                            nearby = preceding.get((e["sid"], e["before"], e["at"]))
                            if nearby and 0 <= at - nearby[0] < 2:
                                _, pages, other_pages = nearby
                                multiple = other_pages > 0
                                big = pages + other_pages > 4096
                                cat = (
                                    "first"
                                    if not multiple
                                    else ("over" if big else "under")
                                )
                                pins = int(e["pinned"]) // 256
                                rule = (
                                    "first or idle"
                                    if not multiple or not int(e["pushes_inflight"])
                                    else (
                                        "full"
                                        if big and tag == "full"
                                        else (
                                            "extra"
                                            if pages + other_pages + pins > 4096
                                            else "under"
                                        )
                                    )
                                )
                                adjacent[
                                    rule, "before" if at < start else "timed"
                                ].append((delta, r.ttft, age, at - start))
                                direct[tag, cat].append(
                                    (
                                        delta,
                                        r.ttft,
                                        age,
                                        pages + other_pages,
                                        at - start,
                                    )
                                )
                            else:
                                direct[tag, "elsewhere"].append(
                                    (delta, r.ttft, age, 0, at - start)
                                )
                            recently = [
                                t
                                for t in proposed[offer["sid"], prefix]
                                if prevrow[1]["admit"]["time"] <= t <= at
                            ]
                            pull = max(
                                (pages for t, pages in reads if at - 2 <= t <= at),
                                default=0,
                            )
                            decisions[tag].append(
                                (
                                    delta,
                                    at - start,
                                    pull * 256,
                                    bool(recently),
                                    at - max(recently) if recently else -1,
                                    age,
                                )
                            )
                            tag += " " + old.phase
            trace[tag] += 1
            allrows.append((name, tag, delta, r.ttft, age))
        print("loads", name, dict(counts))
        print(
            name,
            "writer state invalid",
            invalid_at is not None,
            "full transitions",
            len(samples),
            round(median(samples), 1) if samples else None,
            "routes",
            dict(resets),
            dict(trace),
            flush=True,
        )
    print("fresh", fresh)
    for key, z in sorted(adjacent.items()):
        print(
            "nearby read",
            *key,
            len(z),
            sum(r[0] for r in z),
            *[round(fmean(x), 2) for x in list(zip(*z))[1:]],
        )
    for key, z in sorted(direct.items()):
        print(
            "direct",
            *key,
            len(z),
            sum(r[0] for r in z),
            *[round(fmean(x), 2) for x in list(zip(*z))[1:]],
        )
    for tag, entries in sorted(decisions.items()):
        m = [r for r in entries if r[3]]
        print(
            "exposure",
            tag,
            len(entries),
            "proposed",
            len(m),
            "proposed median lead",
            round(median(r[4] for r in m), 2) if m else None,
            "evictions before first timed request",
            sum(r[1] < 0 for r in entries),
            "recalls nearby",
            sum(r[2] > 0 for r in entries),
            "nearby >=1M",
            sum(r[2] >= 1000000 for r in entries),
            "loss",
            sum(r[0] for r in entries),
        )
    for label in sorted(set(r[1] for r in allrows)):
        rows = [r for r in allrows if r[1] == label]
        print(
            "group",
            label,
            len(rows),
            sum(r[2] for r in rows),
            round(fmean(r[3] for r in rows), 2),
            round(fmean(r[4] for r in rows), 2),
        )


if __name__ == "__main__":
    analyze(Path(sys.argv[1]), sys.argv[2:])
