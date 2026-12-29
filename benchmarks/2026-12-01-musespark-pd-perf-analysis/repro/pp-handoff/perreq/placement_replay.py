"""Join timed MiniLB choices to preceding TP0 queue snapshots.

West8 only, 1P2D on two 2-host slices. Records of identical keys must be
non-overlapping, with client/decision counts equal, retained in order.
Estimate leases using logged assignment through client response. Exclude
missing lookups rather than filling queue values. A one-decision rescore
does not predict throughput and does not propagate choices to later turns.

Run in the directory containing stall/, with the proposed mini_lb_policy.py
on PYTHONPATH. Pass NAME:CAP:LAG_SECONDS:PENDING_SECONDS e.g. run:8:1:0.5.
TMPDIR must contain NAME.r28 (profile export) and the original resident-KV
decisions at ex29-final-events/NAME/router.log. The pending interval is an
approximation to the poll fence. The inputs must be baseline decisions.
For each cohort, print its size, decisions changed and mean observed TTFT.
Flips are all changed decisions and mean queue reduction at fixed state.
"""

import re
import os
import sys
import json
from datetime import datetime, timezone
from collections import deque
from statistics import fmean
from pathlib import Path
import heapq
import ppdecbalance29 as bal
from turn_eviction import routes
from target_mix import extract


def host(url):
    m = re.search(r"-sglang-server-(0-1|1-0)\.", url)
    assert m
    return ["0-1", "1-0"].index(m[1])


def records(base, name, hold):
    p = base / (name + ".r28")
    log = base / "ex29-final-events" / name / "router.log"
    mp = routes(p, log)
    stamp = {}
    with log.open(errors="replace") as f:
        dec = json.JSONDecoder()
        for s in f:
            if '"pool":"decode"' not in s or '{"room"' not in s:
                continue
            d = dec.raw_decode(s[s.index('{"room"') :])[0]
            m = re.search(r"\[(20\d+-\d+-\d+ \d+:\d+:\d+[,.]\d+)\]", s)
            assert m and d["room"] not in stamp
            stamp[d["room"]] = (
                datetime.fromisoformat(m[1].replace(",", "."))
                .replace(tzinfo=timezone.utc)
                .timestamp()
            )
    turns, _ = extract(p)
    profile = {r.start: r for r in turns.values()}
    events = []
    for line in p.open():
        z = json.loads(line)
        meta = z["metadata"]
        start = meta["request_start_ns"] / 1e9
        end = meta["request_end_ns"] / 1e9
        d = mp.get(start)
        if not d:
            continue
        assert d["load_name"] == "decode_resident_kv"
        t = stamp[d["room"]]
        if t > end + 0.25 or t < start - 0.25:
            continue
        events.append((t, start, end, d))
    heaps = [[], []]
    pending = [deque(), deque()]
    seen = set()
    for t, start, end, d in sorted(events, key=lambda z: z[:2]):
        for h in heaps:
            while h and h[0] <= t:
                heapq.heappop(h)
        i = host(d["decision"])
        j = 1 - i
        cnt = len(heaps[i]), len(heaps[j])
        for q in pending:
            while q and q[0] <= t - hold:
                q.popleft()
        counts = len(pending[i]), len(pending[j])
        pending[i].append(t)
        novel = d["key"] not in seen and bool(d["key"])
        seen.add(d["key"])
        heapq.heappush(heaps[i], end)
        r = profile.get(start)
        ref = {host(k): v for k, v in d["sampled_references"]}
        if not r or len(ref) != 2:
            continue
        if d["policy"] == "fallback_no_affinity" and novel:
            yield t, i, ref[i], ref[j], *cnt, *counts, r


def rescore(lb, delta, a, b, ni, nj, pi, pj):
    state = lb.EngineLoads()
    for url, x, c, p in (("A", a, ni, pi), ("B", b, nj, pj)):
        state.update(url, {"num_running_reqs": x[0]})
        if p:
            state.record_dispatch(url, req_count=p)
        state.acquire_inflight(url, req_count=c)
    change = state.placement_queue_cost("A") - state.placement_queue_cost("B")
    return delta + change > 0, change


def compare(name, cap, shift, hold, base, lb):
    x, y = [bal.series(name, r, cap, 2 * cap, 3 * cap) for r in ("decode", "decode2")]
    z = []
    seen = 0
    for t, i, sc, sb, ni, nj, pi, pj, r in records(base, name, hold):
        seen += 1
        sec = int(t) % 86400 - shift
        a = (x, y)[i].get(sec)
        b = (x, y)[1 - i].get(sec)
        if a is None or b is None:
            continue
        chosen, delta = rescore(lb, sc - sb, a, b, ni, nj, pi, pj)
        z.append(
            (
                chosen,
                a[1] - b[1],
                a[1] >= 8 and b[1] == 0,
                b[1] >= 8 and a[1] == 0,
                r.ttft,
                ni - nj,
                r.prompt,
                r.new,
                delta,
                sc - sb,
            )
        )
    over = [r for r in z if r[2]]
    under = [r for r in z if r[3]]
    swapped = [r for r in z if r[0]]

    def avg(seq, i):
        return round(fmean(r[i] for r in seq), 2) if seq else None

    print(
        name,
        shift,
        hold,
        seen,
        len(z),
        "chose_busy",
        len(over),
        sum(r[0] for r in over),
        avg(over, 4),
        "chose_free",
        len(under),
        sum(r[0] for r in under),
        avg(under, 4),
        "flips",
        len(swapped),
        avg(swapped, 1),
        "to_longer_queue",
        sum(r[1] < 0 for r in swapped),
        "original_non_min",
        sum(r[9] > 0 for r in z),
        flush=True,
    )


if __name__ == "__main__":
    import mini_lb_policy as lb

    base = Path(os.environ["TMPDIR"])
    for spec in sys.argv[1:]:
        name, cap, shift, hold = spec.split(":")
        compare(name, int(cap), int(shift), float(hold), base, lb)
