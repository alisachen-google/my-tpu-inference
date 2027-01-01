"""Check old trace-prefix hypotheses against observed P hits and PP0 service."""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pp_peak_work import Trace, assign, raw, records, seconds, spans
from pp_store_gap import load


def crosscheck(r, trace, n):
    base = np.load(r.memo / (n + ".rows.npz"))
    x, owners = base["x"], base["owners"]
    s, h, c = records(n, r, trace)
    full, small, diag = raw(n, r, x)
    m = assign(n, r, x, owners, s, full, small, diag)
    (ratio,) = [
        float(a["total_required"])
        for a in csv.DictReader(r.ratios.open())
        if a["run"] == n and int(a["proposed_d"]) == 3
    ]
    start, stop = map(
        seconds, Path("stall", n + ".collect.txt").read_text().split()[2:5:2]
    )
    pos = ((x[:, 0] - start) // 60).astype(int)
    high = np.bincount(pos, weights=x[:, 10] / 1e3)[pos] * ratio > 60
    active = pos < ((stop - start) // 60)
    p, pushes, drops, offers, routes, a, b = load(n, r.routes / n / "router.log")
    defaultdict(list)
    for t, e, f in p:
        if e not in ("bootstrap", "admit"):
            continue
        z = s.get(f["room"])
        if z is None:
            continue
        z["sid"] = f["sid"]
        if e == "admit":
            assert z["p"] == int(f["prompt"]) and z["pc"] == int(f["device"]) + int(
                f["host"]
            )
            z["admitted"] = t
    id2room = {id(v): k for k, v in s.items()}
    # A key includes the source trace and outer index as well as turn, agent and conversation.
    from pp_peak_work import json, key

    observed = {}
    for rawr in map(json.loads, Path("perreq", n + ".jsonl").open()):
        meta = rawr["metadata"]
        if meta["benchmark_phase"] != "profiling" or meta["was_cancelled"]:
            continue
        stamp = meta["request_start_ns"] / 1e9
        assert stamp not in observed
        observed[stamp] = key(meta)
    hits = {}
    for z in s.values():
        if "sid" not in z:
            continue
        k = (observed[z["start"]], z["p"], z["sid"])
        assert k not in hits
        hits[k] = z["pc"]
    result = {}
    for j, z in m.items():
        seg, same = spans(z, h[z["tid"]], 120, True)
        old = [(lower, u) for lower, u, c in seg if c == "old"]
        if not old:
            continue
        ((lower, u),) = old
        room = id2room[id(z)]
        of = offers.get(room)
        cat = "unknown"
        window = 0
        extra = 0
        still = False
        if of and z.get("sid"):
            t, worker, f = of
            sid = f["sid"]
            assert z["offer"] == int(f["offered_pages"]) * 256
            assert sid == z["sid"]
            extra = max(0, min(int(f.get("stored_pages", 0)) * 256, u) - lower)
            window = f.get("reason") == "window_missing"
            history = [ev for ev in pushes[sid] if ev[0] < t]
            local = [ev for ev in history if ev[1] == worker]
            remote = [ev for ev in history if ev[1] != worker]
            if z["offer"] > lower:
                cat = "offered"
            elif window:
                cat = "window"
            elif not history:
                cat = "no_push"
            else:
                source = local or remote
                ts, w, q = max(source, key=lambda item: item[0])
                cat = "same" if local else "other"
                drop = [d for d in drops[sid] if d[1] == w and ts <= d[0] <= t]
                still = (
                    not drop
                    and int(q.get("windows", 0)) > 0
                    and int(q["len"]) >= u - 512
                )
                if drop:
                    cat += "_evicted"
                elif int(q["len"]) < lower + 1024:
                    cat += "_short"
        from kvcauses import shared

        trials = [
            v
            for v in h[z["tid"]]
            if v is not z and v["ft"] <= z["at"] and v["h"] and v["start"] < z["at"]
        ]
        same_sid = max(
            [0]
            + [
                min(v["p"], int(64 * shared(v["h"], z["h"]) * z["scale"]))
                for v in trials
                if v.get("sid") and v["sid"] == z.get("sid")
            ]
        )
        overlaps = sum(v.get("sid") == z.get("sid") for v in trials)
        result[j] = (
            cat,
            same,
            lower,
            u,
            still,
            extra,
            observed[z["start"]],
            z["p"],
            z.get("sid"),
            same_sid,
            overlaps,
        )
    # Assign only verified complete rows. Do not count shared time as removable.
    parts = []
    for i, pref, w, j in owners:
        if j not in result:
            continue
        cat, same, lower, u, still, extra, key0, p, sid, same_sid, overlaps = result[j]
        lo = max(lower, pref)
        hi = min(u, pref + w)
        if hi <= lo:
            continue
        label = "high" if high[i] else "other"
        parts.append(
            (
                (key0, p, sid),
                label if active[i] else "drain",
                j,
                cat,
                same,
                still,
                lo,
                hi,
                i,
                x[i, 10] / 1000,
                x[i, 2],
                max(0, min(hi, lower + extra) - lo),
                max(0, min(hi, same_sid) - lo),
                overlaps,
            )
        )
    print(n, "old", len(result), "segments", len(parts), file=sys.stderr, flush=True)
    return hits, parts


def aggregate(n, data):
    matches = [z for k, (z, _) in data.items() if k != n]
    no_sid = [{(k, p): value for (k, p, sid), value in u.items()} for u in matches]
    no_len = [{k: (p, value) for (k, p, sid), value in u.items()} for u in matches]
    tally = defaultdict(Counter)
    calls = defaultdict(set)
    for (
        key,
        label,
        j,
        cat,
        same,
        still,
        lower,
        u,
        i,
        sec,
        total,
        extra,
        prov,
        overlaps,
    ) in data[n][1]:
        other = [z[key] for z in matches if key in z]
        exact = [z[key[:2]] for z in no_sid if key[:2] in z]
        peers = [
            min(key[1], z[key[0]][1])
            for z in no_len
            if key[0] in z and abs(z[key[0]][0] - key[1]) <= max(1024, key[1] * 0.02)
        ]
        gap = u - lower
        better = max(0, min(max(other, default=0), u) - lower)
        for kind in ("all", cat):
            for group in ("all", label):
                k = (n, group, kind)
                calls[k].add(j)
                tally[k].update(
                    tokens=gap,
                    pure_s=sec * (gap == total),
                    better_s=sec * (better == total),
                    fraction_s=sec * gap / total,
                    seen=gap * bool(other),
                    better=better,
                    same=gap * same,
                    still=gap * still,
                    window=extra,
                    prior_sid=prov,
                    anyprior=gap * (overlaps > 0),
                    exact=gap * bool(exact),
                    exact_hit=max(0, min(u, max(exact, default=0)) - lower),
                    like=gap * bool(peers),
                    like_hit=max(0, min(u, max(peers, default=0)) - lower),
                )
    for k, z in sorted(tally.items()):
        yield dict(run=k[0], group=k[1], location=k[2], requests=len(calls[k]), **z)


def main(r):
    trace = Trace()
    d = {n: crosscheck(r, trace, n) for n in r.names}
    w = None
    for n in d:
        for row in aggregate(n, d):
            if w is None:
                w = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                w.writeheader()
            w.writerow(
                {
                    k: round(float(v), 7) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for d in ("steps", "memo", "clocks", "routes", "holds", "ratios"):
        p.add_argument(d, type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("names", nargs="+")
    main(p.parse_args())
