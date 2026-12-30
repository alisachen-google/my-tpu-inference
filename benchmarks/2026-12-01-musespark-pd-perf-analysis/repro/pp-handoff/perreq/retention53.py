"""Replay decode FULL page pressure using private exports and the trusted trace index.

This is a sensitivity model. D placement, offer timestamps and request lengths
come from one job. Logical sharing uses original 64-token blocks as a proxy
for replayed tokens. Model pages are evicted in LRU order. Locks use whole
request lifetimes with final output conservatively reserved from admission.
Only aggregates are printed. Radix node eviction, dynamic allocation,
window tombstones and physical transfer overlap are outside the model.
"""

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import re
import numpy as np
import kvcauses
from lrumodel29 import replay
from reload53 import analyze

PAGE = 256
CAP = 6_614_784


def admission(folder):
    offers = {}
    for path in folder.glob("*-decode-*.part"):
        i = int(path.name.split("-decode-")[-1].split("-")[0])
        with path.open(errors="replace") as stream:
            for line in stream:
                if "ev=store_offer " not in line:
                    continue
                match = re.search(r"\broom=(\d+)\b", line)
                if not match:
                    continue
                sec = (
                    datetime.fromisoformat(line[1:20])
                    .replace(tzinfo=timezone.utc)
                    .timestamp()
                )
                room = match[1]
                if room in offers:
                    offers[room] = None
                else:
                    offers[room] = (i, sec)
    return offers


def tasks(n, folder, events):
    _, client, held, route = analyze(n, folder, events)
    offers = admission(events / n)
    trace = kvcauses.Trace()
    with client.open() as f:
        records = sorted(
            [json.loads(line) for line in f],
            key=lambda o: o["metadata"]["request_start_ns"],
        )
    d_by_endpoint = {}
    for item in route.values():
        if not item:
            continue
        k = str(item["room"])
        if k in held:
            assert d_by_endpoint.setdefault(item["decision"], held[k][0]) == held[k][0]
    timelines = [[], []]
    families = defaultdict(list)
    prev = {}
    unique = 0
    counts = Counter()
    for rec in records:
        d = rec["metadata"]
        if d["benchmark_phase"] != "profiling" or d.get("was_cancelled"):
            continue
        start = d["request_start_ns"] / 1e9
        end = d["request_end_ns"] / 1e9
        r = route.get(start)
        if not r:
            counts["unmapped"] += 1
            continue
        j = d_by_endpoint[r["decision"]]
        key = str(r["room"])

        def val(k, rec=rec):
            return (rec["metrics"].get(k) or {}).get("value") or 0

        prompt = int(val("usage_prompt_tokens") or val("input_sequence_length"))
        out = int(val("output_sequence_length"))
        first = min(end, start + val("time_to_first_token") / 1000)
        if offers.get(key):
            rank, sec = offers[key]
            assert rank == j
            counts["offers"] += 1
            counts["inside"] += int(start - 1 <= sec <= first + 1)
        else:
            sec = start
        have = held.get(key, (j, None, 0, None))[2]
        pages = prompt // PAGE
        init = ()
        common = 0
        token_ids = trace.entry(d)
        fam = families[d["source_trace_id"]]
        if token_ids and token_ids.get("h") and token_ids["in"]:
            counts["indexed"] += 1
            for old, ids in fam:
                shared = kvcauses.shared(old["h"], token_ids["h"]) * 64
                z = min(pages, len(ids), int(shared * prompt / token_ids["in"]) // PAGE)
                if z > common:
                    init = ids
                    common = z
        else:
            token_ids = None
        reserve = max(pages, (prompt + out - 1 + PAGE - 1) // PAGE)
        block = init[:common] + tuple(range(unique, unique + reserve - common))
        unique += reserve - common
        if token_ids:
            fam.append((token_ids, block[:pages]))
        p = prev.get(d["x_correlation_id"])
        age = start - p[1] if p and p[0] == j else -1
        prev[d["x_correlation_id"]] = (j, end)
        actual = (prompt + PAGE - 1 - have) // PAGE
        row = (
            j,
            start * 1e6,
            first * 1e6,
            end * 1e6,
            prompt,
            out,
            0,
            sec * 1e6,
            0,
            0,
            0,
            actual,
            0,
            have,
            0,
        )
        timelines[j].append((row, block, pages, True, age))
    return timelines, counts


def simulate(groups, offset, retain, capacities):
    def compute(size):
        return np.concatenate(
            [replay(tasks, size, offset, retain=retain) for tasks in groups]
        )

    original = compute(CAP)
    measured = original[:, 5]
    base = original[:, 6]
    big = measured >= 256
    low = (original[:, 4] >= 0) & (original[:, 4] <= 30)
    high = original[:, 4] > 120
    result = {
        "measured_pages": int(sum(measured)),
        "sim_base_pages": int(sum(base)),
        "base_excess_abs": int(np.abs(base - measured).sum()),
        "clients": len(measured),
        "overcommit": int(sum(original[:, 7] > CAP // PAGE)),
        "n_big": int(sum(big)),
        "big_captured": int(sum(big & (base >= 256))),
        "scenarios": {},
    }
    for cap in capacities:
        now = compute(cap)
        after = now[:, 6]
        assert np.all(now[:, 5] == measured)
        assert np.all(after <= base)
        gain = base - after
        matched = np.minimum(gain, np.maximum(0, measured - after))
        result["scenarios"][cap] = dict(
            saved=int(sum(gain)),
            pct=round(100 * sum(gain) / sum(base), 3),
            changed=int(sum(gain > 0)),
            observed_compatible=int(sum(matched)),
            short=int(sum(matched[low])),
            long=int(sum(matched[high])),
            large=int(sum(matched[big])),
        )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name")
    cli.add_argument("--scratch", type=Path, required=True)
    cli.add_argument("--events", type=Path, required=True)
    cli.add_argument("--retain-output", action="store_true")
    cli.add_argument("--offset", type=float, default=0.5)
    cli.add_argument(
        "--capacity",
        type=int,
        nargs="+",
        default=[7_267_072, 7_658_240, 8_410_112, 9_512_960],
    )
    args = cli.parse_args()
    groups, counts = tasks(args.name, args.scratch, args.events)
    result = simulate(groups, args.offset, args.retain_output, args.capacity)
    print(json.dumps(dict(counts=counts, **result)))


if __name__ == "__main__":
    main()
