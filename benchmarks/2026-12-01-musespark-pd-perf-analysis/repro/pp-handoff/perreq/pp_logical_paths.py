"""Logical page paths from private client data and the trusted AgentX index.

Raw paths and keys never leave the process. No generated tokens are inferred.
"""

import json
from array import array
from collections import Counter, defaultdict
from pathlib import Path

import kvcauses as k

PAGE = 256
WIDTH = 2


def paths(profile, order="arrival", limit=0, source="scaled"):
    trace = k.Trace()
    family = defaultdict(list)
    seq = []
    for line in Path(profile).open():
        r = json.loads(line)
        m = r["metadata"]
        entry = trace.entry(m)
        metrics = r.get("metrics") or {}

        def val(name):
            return (metrics.get(name) or {}).get("value") or 0

        p = int(val("input_sequence_length"))
        if not p or m.get("was_cancelled"):
            continue
        t = m["request_start_ns"] / 1e9
        end = t + val("time_to_first_token") / 1000
        at = t if order == "arrival" else (end if order == "first" else 0.5 * (t + end))
        prev = int(val("usage_prompt_cache_read_tokens"))
        seq.append(
            (
                at,
                len(seq),
                m["source_trace_id"],
                entry,
                p,
                prev,
                m["benchmark_phase"] == "profiling",
            )
        )
    fresh = 0
    totals = Counter()
    for at, j, key, e, p, c, timed in sorted(seq):
        n = (p - 1) // PAGE
        if n < 1:
            continue
        chosen = ()
        shared = 0
        hashed = bool(e and e.get("h") and e.get("in"))
        if hashed:
            scale = p / e["in"] if source == "scaled" else 1
            for h, ids in family[key]:
                same = min(n, len(ids), int(k.shared(h, e["h"]) * 64 * scale) // PAGE)
                if same > shared:
                    chosen, shared = ids, same
        ids = (
            chosen[:shared] + array("q", range(fresh + 1, fresh + 1 + n - shared))
            if shared
            else array("q", range(fresh + 1, fresh + 1 + n))
        )
        fresh += n - shared
        assert len(ids) == n
        if hashed:
            family[key].append((e["h"], ids))
        if timed:
            totals.update(
                dict(
                    timed=1,
                    hashed=int(hashed),
                    prompt=p,
                    cache=c,
                    max_forward=shared * PAGE,
                )
            )
        yield ids, timed, c
        if limit and totals["timed"] >= limit:
            break


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        r = list(paths(name))
        print(
            Path(name).stem,
            len(r),
            sum(t for _, t, _ in r),
            sum(c for _, t, c in r if t),
            sum(len(ix) * PAGE for ix, t, _ in r if t),
        )
