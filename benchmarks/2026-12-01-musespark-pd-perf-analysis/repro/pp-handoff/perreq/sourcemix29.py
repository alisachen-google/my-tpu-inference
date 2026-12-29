"""Same-session history and an independent check against common source blocks.

Use burstrooms29 outputs and the private local source index defined in kvcauses.
Print counts, incoming pages, offered pages, successful recalls, incoming pages
on those recalls, fresh tokens, and decoder-held pages, in that order.
"""

from collections import defaultdict

import numpy as np
import orjson

import kvcauses as K
from aligned29 import BOUNDS, NAMES
from paired_recency import history

trace = K.Trace()


def observed(name):
    turns, previous = history(name + ".r28")
    rr = np.load(name + ".brooms29.npy")
    by = {}
    for r in rr:
        k = (r[1], r[4], r[6])
        by[k] = r if k not in by else None
    rows = {
        key: by.get((round(q.start % 86400 * 1e6), q.prompt, q.output))
        for key, q in turns.items()
    }
    lo, hi = BOUNDS[NAMES.index(name)]

    def pick(r):
        return r is not None and (lo + 3) * 1e6 <= r[2] < (hi - 2) * 1e6

    info = {}
    with open(name + ".r28", "rb") as stream:
        for line in stream:
            m = orjson.loads(line)["metadata"]
            if m["benchmark_phase"] != "profiling":
                continue
            k = tuple(
                m[a]
                for a in (
                    "conversation_id",
                    "turn_index",
                    "source_trace_id",
                    "source_outer_idx",
                    "agent_depth",
                )
            )
            if k not in turns:
                continue
            t = trace.entry(m)
            if t and t.get("h") and t["in"]:
                info[k] = t
    print(name, len(turns), sum(map(pick, rows.values())), len(info), flush=True)
    return turns, previous, rows, info, pick


def source(name):
    turns, previous, rows, info, pick = observed(name)
    tab = defaultdict(list)
    family = defaultdict(list)
    for k, q in sorted(turns.items(), key=lambda p: p[1].start):
        r = rows[k]
        t = info.get(k)
        past = []
        if t:
            scale = q.prompt / t["in"]
            for a in family[k[2]]:
                z = turns[a]
                if z.end > q.start:
                    continue
                b = min(
                    q.prompt, z.prompt, int(K.shared(info[a]["h"], t["h"]) * 64 * scale)
                )
                past.append((b // 256, z.end, a))
            family[k[2]].append(k)
        if not pick(r) or r[14] < 256 or r[5] >= 8192:
            continue

        def add(cat, r=r):
            tab[cat].append((1, r[14], r[10], r[11], r[14] * r[11], r[5], r[13] // 256))

        add("all")
        if k in previous:
            a, g = previous[k]
            j = rows.get(a)
            if j is not None:
                d = "same" if r[0] == j[0] else "other"
                add("previous " + d)
                add("time " + d + str(np.searchsorted([5, 20, 60, 120, 240], g)))
                add(
                    d
                    + " coverage "
                    + (
                        "full"
                        if r[10] * 256 >= q.prompt - q.new
                        else ("partial" if r[10] > 0 else "none")
                    )
                )
            else:
                add("prev unknown")
        else:
            add("no prior")
        if not past:
            add("no history")
            continue
        b, _end, a = max(past)
        j = rows.get(a)
        if b * 256 + 2048 < q.prompt - q.new:
            add("limited history")
            continue
        if j is None:
            add("no D")
            continue
        add("trace " + ("same" if r[0] == j[0] else "other"))
        if k in previous and a == previous[k][0]:
            add("trace prev")
    for key in sorted(tab.keys()):
        print(key, *np.sum(tab[key], axis=0))


if __name__ == "__main__":
    for n in [NAMES[0]] + NAMES[2:]:
        source(n)
