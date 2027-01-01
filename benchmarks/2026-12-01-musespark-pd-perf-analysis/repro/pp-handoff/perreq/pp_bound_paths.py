"""Sensitivity to replay text lengths. Repair only an existing source match.
The recorded prefix is a length constraint on prompts at input construction.
No recorded cache hit is inserted into the simulated cache. A successful repair
requires an earlier request in the same source family with a matching hash run.
"""

import json
import sys
from array import array
from collections import Counter, defaultdict

import kvcauses as k
import numpy as np
from pp_logical_paths import PAGE


def aligned(source, facts, offers, plan):
    assert plan in ("floor", "anchor", "client", "exact")
    rows = []
    trace = k.Trace()
    for line in source.open():
        q = json.loads(line)
        meta = q["metadata"]

        def val(name):
            return int((((q.get("metrics") or {}).get(name) or {}).get("value")) or 0)

        p = val("input_sequence_length")
        if p <= PAGE or meta.get("was_cancelled"):
            continue
        rows.append(
            (
                meta["request_start_ns"],
                meta["source_trace_id"],
                trace.entry(meta),
                p,
                val("usage_prompt_cache_read_tokens"),
                meta["benchmark_phase"] == "profiling",
            )
        )
    hist = defaultdict(list)
    fresh = 0
    j = -1
    full = {
        int(m[0]): int(m[4]) // PAGE
        for m in np.load(facts / (source.stem + ".matched.npy"))
    }
    totals = Counter()
    for _, tr, e, p, c, timed in sorted(rows, key=lambda r: r[0]):
        n = (p - 1) // PAGE
        need = 0
        observed = False
        if timed:
            j += 1
            if plan == "client":
                need = min(n, c // PAGE)
            elif offers[j, 2]:
                observed = j in full
                need = full.get(j, int(offers[j, 3] + offers[j, 4]))
            assert 0 <= need <= n
        best = 0
        prior = None
        options = []
        if e and e.get("h") and e.get("in"):
            for q, ids, prev in hist[tr]:
                blocks = k.shared(q["h"], e["h"])
                if not blocks:
                    continue
                span = blocks * 64
                keep = min(n, len(ids), int(span * (p / e["in"])) // PAGE)
                if keep > best:
                    prior = ids
                    best = keep
                if need > 0 and len(ids) >= need:
                    cover = max(
                        keep, int(span * (prev / q["in"])) // PAGE, int(span // PAGE)
                    )
                    if cover >= need or (cover + 1 >= need and plan == "exact"):
                        options.append((min(need, keep), cover, ids))
        old = best
        if need and best < need and options:
            prior = max(options, key=lambda r: (r[0], r[1]))[2]
            best = need
            totals["extended"] += 1
            totals["more"] += best - old
        if observed and 0 < need < best and plan in ("anchor", "exact"):
            if plan == "exact" or (old - need) <= 8:
                best = need
                totals["cut"] += 1
                totals["less"] += old - best
        if best < need:
            totals["unresolved"] += 1
            totals["uncovered"] += need - best
        ids = array("q", range(fresh + 1, fresh + 1 + n - best))
        if best:
            ids = prior[:best] + ids
        assert len(ids) == n
        fresh += n - best
        if e and e.get("h") and e.get("in"):
            hist[tr].append((e, ids, p))
        yield ids, timed, c
    assert j + 1 == len(offers)
    print(plan, dict(totals), file=sys.stderr)
