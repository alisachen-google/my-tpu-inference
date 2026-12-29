"""Measure code events for the same successfully profiled calls as vacancy29."""

import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from target_mix import extract

from turn_eviction import events, routes
from vacancy29 import ledger, recover


def measure(name, root):
    profile = root / (name + ".r28")
    folder = root / "ex29-final-events" / name
    turns, _ = extract(profile)
    rooms, _, _ = events(folder)
    mapping = routes(profile, folder / "router.log")
    mapping.update(recover(profile, folder, turns, mapping, rooms))
    table = ledger(turns, mapping, rooms)
    required = (
        "store_offer",
        "recall_offer",
        "recall_eval",
        "recall_decision",
        "recall_landed",
        "recall_done",
        "bootstrap",
        "admit",
    )
    samples = defaultdict(list)
    c = Counter()
    for key, q in turns.items():
        _, room = table[q.start]
        samples["all"].append((q.prompt, q.new, q.ttft, q.output))
        if q.new >= 65536:
            samples["large"].append((q.prompt, q.new, q.ttft, q.output))
            samples["initial" if key[1] == 0 else "repeat"].append(
                (q.prompt, q.new, q.ttft, q.output)
            )
        if not room:
            continue
        dec = room.get("recall_decision")
        done = room.get("recall_done")
        c["late"] += int(bool(room.get("recall_late")))
        c["landed"] += int(bool(room.get("recall_landed")))
        c["pull"] += int(bool(dec and dec["decision"] == "pull"))
        c["pulled"] += int(bool(done and done["pulled"] == "1"))
        if not dec or dec["decision"] != "pull":
            continue
        if not done or done["pulled"] != "1":
            continue
        if any(not room.get(k) for k in required):
            c["no_fields"] += 1
            continue
        stamps = [room[k]["time"] for k in required]
        gaps = [y - x for x, y in zip(stamps, stamps[1:])]
        if min(gaps) < 0:
            c["out_of_order"] += 1
            continue
        took = float(room["recall_landed"]["took"])
        tok = int(dec["pages"]) * 256
        point = (*gaps, took, stamps[6] - stamps[0], q.ttft, tok, q.new)
        samples["pull"].append(point)
        samples[
            "<=128k" if tok <= 131072 else "<=256k" if tok <= 262144 else ">256k"
        ].append(point)
    print(name, dict(c))
    print("all, cut, first/repeat: n prompt fresh TTFT output")
    for group in ("all", "large", "initial", "repeat"):
        x = samples[group]
        print(group, len(x), *[round(sum(v), 2) for v in zip(*x)])
    print(
        "pull: n offer-recv recv-eval eval-decision decision-land land-done done-bootstrap bootstrap-checkpoint measured_ask_to_land offer-bootstrap TTFT pulled_tokens fresh"
    )
    for group in ("pull", "<=128k", "<=256k", ">256k"):
        x = samples[group]
        print(group, len(x), *[round(mean(v), 4) for v in zip(*x)])


if __name__ == "__main__":
    for n in sys.argv[1:]:
        measure(n, Path.cwd())
