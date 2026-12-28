"""Trace recorded full-page counts and the overlap of recall requests.
Rank zero's recall_decision to recall_landed or recall_done includes non-send work.
Each recall is mapped to its decode via store_offer room. Does not model
simultaneous push and recall or service-time changes.
"""

import collections
import sys
from pathlib import Path

import storesize as s


def stats(x):
    y = sorted(x)
    return (
        [
            len(y),
            *[y[int(q * (len(y) - 1))] for q in (0.5, 0.95, 0.99, 1)],
            *[sum(a > t for a in y) for t in (1024, 2048, 3072, 4096)],
        ]
        if y
        else []
    )


def main(run, start):
    t0 = s.sec(start)
    rooms = {}
    for i, replica in enumerate(("decode", "decode2")):
        pushes = []
        incomplete = 0
        for t, event, k in s.trace_lines(Path("stall") / f"{run}.{replica}.gz", "TP0"):
            if event == "store_offer":
                rooms[k["room"]] = i
            if (
                event == "store_push"
                and t0 <= t < t0 + 3600
                and k["result"] == "stored"
            ):
                if k.get("new_pages", "").isdigit():
                    pushes.append(int(k["new_pages"]))
                else:
                    incomplete += 1
        print(replica, "push", stats(pushes), "incomplete", incomplete)
    active = collections.defaultdict(dict)
    recalls, counts = [], []
    missing = 0
    for t, event, k in s.trace_lines(Path("stall") / f"{run}.prefill.gz", "PP0"):
        if "room" not in k or event not in (
            "recall_done",
            "recall_decision",
            "recall_landed",
        ):
            continue
        room = k["room"]
        on = active[rooms.get(room)]
        if event in ("recall_done", "recall_landed"):
            on.pop(room, None)
        elif k.get("decision") == "pull" and k.get("pages", "").isdigit():
            on[room] = int(k["pages"])
            if t0 <= t < t0 + 3600:
                missing += room not in rooms
                recalls.append(on[room])
                counts.append(sum(on.values()))
    print(
        "recall",
        stats(recalls),
        "unknown",
        missing,
        "unfinished",
        sum(map(len, active.values())),
    )
    print("same decode overlap", stats(counts))


if __name__ == "__main__":
    main(*sys.argv[1:])
