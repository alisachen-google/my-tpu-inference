"""Join device step rows to actual P admission and D held prefixes.

Run in the directory with stall/ and perreq/. Keep joined inputs private.
Routes are matched by the key and both clock boundaries. Never fill in
missing ranks, ambiguous first chunks, or unknown prior trace identities.
"""

import argparse
import csv
import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from kvcauses import Trace, shared, value
from pp_matched_landing import data
from pp_ratio_budget import seconds
from pp_room_phases import events
from pp_route_bracket import bounded_routes


def key(m):
    return tuple(
        m[a]
        for a in (
            "conversation_id",
            "turn_index",
            "source_trace_id",
            "source_outer_idx",
            "agent_depth",
        )
    )


def records(n, r, trace):
    with redirect_stdout(sys.stderr):
        turns, obs = data(n, r.routes, r.holds, 256)
    route = bounded_routes(Path("perreq", n + ".jsonl"), r.routes / n / "router.log")
    hist = events(r.clocks / (n + ".cri"))
    cohorts = defaultdict(list)
    selected = {}
    checks = Counter()
    for raw in map(json.loads, Path("perreq", n + ".jsonl").open()):
        m = raw["metadata"]
        if m["was_cancelled"]:
            continue
        s = m["request_start_ns"] / 1e9
        e = trace.entry(m)
        p = int(value(raw, "usage_prompt_tokens"))
        if not p:
            continue
        f = s + value(raw, "time_to_first_token") / 1e3
        z = dict(
            p=p,
            h=e["h"] if e and e.get("h") else (),
            scale=p / e["in"] if e and e.get("in") else 0.0,
            start=s,
            ft=f,
            end=m["request_end_ns"] / 1e9,
            session=m.get("x_correlation_id"),
            tid=m["source_trace_id"],
        )
        cohorts[z["tid"]].append(z)
        if m["benchmark_phase"] != "profiling":
            continue
        k = key(m)
        if k not in obs:
            continue
        t, v = turns[k], obs[k]
        assert t.prompt == p and abs(t.start - s) < 0.000001
        q = route[t.start]
        room = str(q["room"])
        marks = hist[room]
        if not all(marks.get(a) for a in ("bootstrap", "store_offer", "admit")):
            continue
        b, o, a = [marks[a][2] for a in ("bootstrap", "store_offer", "admit")]
        assert int(a["prompt"]) == int(b["prompt"]) == p
        if b["device"] == "-":
            continue
        pc = int(a["device"]) + int(a["host"])
        bo = int(b["device"]) + int(b["host"])
        off = int(o["offered_pages"]) * 256
        assert v.p_cached == max(pc, v.held) and 0 <= pc <= p
        assert room not in selected
        z.update(
            pc=pc,
            host=int(a["host"]),
            held=v.held,
            offer=off,
            boot=bo,
            recalled=int(b["recalled"]),
            reported=v.p_cached,
            cut=marks["admit"][0],
            target=q["decision"],
        )
        selected[room] = z
        checks.update(
            linked=1,
            work=p - pc,
            correct=max(v.held - pc, 0),
            correct_n=v.held > pc,
            possible=max(0, v.held - bo),
            offer_top=max(0, off - pc),
            boot_top=max(0, bo - pc),
        )
    return selected, cohorts, checks


def raw(n, r, x):
    raw = []
    diags = {}
    batch = -1
    seq = 0
    diag0 = [
        line.split()
        for line in (r.steps / (n + ".recomp.tsv")).read_text().splitlines()
        if line.split()[2] == "0"
    ]
    cache = r.cache / (n + ".rowraw.json") if r.cache else None
    stamp = [
        (Path("stall", n + ".prefill.gz")).stat().st_mtime_ns,
        (r.steps / (n + ".recomp.tsv")).stat().st_mtime_ns,
    ]
    if cache and cache.exists():
        st, batch, raw, diags = json.loads(cache.read_text())
        assert st == stamp
        diags = {int(k): v for k, v in diags.items()}
    else:
        with gzip.open(Path("stall", n + ".prefill.gz"), "rb") as f:
            for seq, line in enumerate(f, 1):
                if b" PP0 " not in line:
                    continue
                if b"Prefill batch" in line:
                    batch += 1
                if b"[dram-offload-trace] ev=admit " in line:
                    a = dict(re.findall(rb"(room|prompt|device|host)=(\d+)", line))
                    raw.append(
                        (
                            batch,
                            a[b"room"].decode(),
                            int(a[b"prompt"]),
                            int(a[b"device"]) + int(a[b"host"]),
                        )
                    )
                if b"Recompute diag: rid=" in line:
                    v = dict(
                        re.findall(
                            rb"(isl|full_kv_hit|prefix|uncached|host_loaded|host_promised)=(\d+)",
                            line,
                        )
                    )
                    if b"full_kv_hit" not in v:
                        continue
                    rec = diag0[len(diags)]
                    found = tuple(
                        int(v[k.encode()])
                        for k in (
                            "isl",
                            "prefix",
                            "uncached",
                            "full_kv_hit",
                            "host_loaded",
                            "host_promised",
                        )
                    )
                    assert (
                        found[:3] == tuple(map(int, rec[5:8]))
                        and found[4] == int(rec[9])
                        and (b"rid=" + rec[4].encode() + b" ") in line
                    )
                    diags[int(rec[0])] = found
        assert len(diags) == len(diag0)
        if cache:
            cache.write_text(json.dumps([stamp, batch, raw, diags]))
    b = np.asarray(
        [
            [int(s) for s in z[4:8]]
            for z in (
                line.split()
                for line in (r.steps / (n + ".batch.tsv")).read_text().splitlines()
            )
            if z[1] == "0"
        ]
    )
    assert len(b) == batch + 1, (len(b), batch + 1)
    (start,) = [
        i
        for i in np.where(b[:, 1] == x[0, 2])[0]
        if np.array_equal(b[i : i + len(x), :3], x[:, 1:4])
    ]
    small = [
        (room, p, c)
        for pos, room, p, c in raw
        if start <= pos < start + len(x) and p - c < 4096
    ]
    return raw, small, diags


def assign(n, r, x, owners, selected, raw, small, diags):
    index = defaultdict(list)
    for room, z in selected.items():
        index[z["p"], z["pc"]].append(room)
    uses = Counter()
    cand = {}
    fks = {}
    cnt = Counter()
    day = int(next(iter(selected.values()))["start"] // 86400) * 86400
    for i, p, c, j in owners:
        if not j or j in cand:
            continue
        if j < 0:
            room, m, old = small[-j - 1]
            if p != old:
                continue
            assert p + c <= m
            poss = [room] if room in selected else []
            fk = old
        else:
            m, old, work, fk, loaded, prom = diags[j]
            if p != old:
                continue
            assert p + c <= m and m - old == work
            t = x[i, 0] + day
            poss = [
                u
                for u in index[m, p]
                if selected[u]["start"] - 0.05
                <= t
                <= min(selected[u]["ft"], selected[u]["cut"]) + 0.05
            ]
        uses.update(poss)
        cand[j] = poss
        fks[j] = fk
        cnt["large" if j > 0 else "small"] += 1
        cnt["candidates" + str(min(len(poss), 2))] += 1
    matched = {}
    for j, poss in cand.items():
        if len(poss) != 1 or uses[poss[0]] != 1:
            continue
        z = selected[poss[0]]
        z["fk"] = max(z["pc"], min(z["p"], fks[j]))
        matched[j] = z
        cnt["large_ok" if j > 0 else "small_ok"] += 1
    for i, p, w, j in owners:
        if j not in matched:
            continue
        z = matched[j]
        assert z["pc"] <= p < p + w <= z["p"]
        if "at" not in z:
            assert p == z["pc"]
            z["at"] = day + x[i, 0]
        cnt.update(work=w, gap=min(w, max(0, z["held"] - p)))
    print(n, dict(cnt), file=sys.stderr, flush=True)
    return matched


def spans(r, family, age, lax):
    # Prefer observed evidence. A positive D hold beyond P's cache hit is
    # direct evidence of duplicate computation, not of a legal return route.
    p, h = r["p"], r["pc"]
    at = r["at"]
    earlier = []
    flying = 0
    for q in family:
        if q is r or q["start"] > at or not q["h"]:
            continue
        v = shared(q["h"], r["h"]) * 64
        if not v:
            continue
        n = min(p, int(v * r["scale"]))
        if not lax:
            # Lower-confidence estimates can be very long on retokenized forks.
            # Test stability by taking the smaller scaled overlap, minus two pages.
            n = max(0, min(n, int(v * q["scale"]), q["p"]) - 512)
        if q["ft"] <= at:
            earlier.append((n, q))
        elif q.get("at", q.get("cut", float("inf"))) < at:
            flying = max(flying, n)
    done = max((k for k, _ in earlier), default=0)
    last = max((q["end"] for k, q in earlier if k + 512 >= done), default=0)
    old = at - last >= age
    recent_same = any(
        q["session"] and r["session"] == q["session"]
        for k, q in earlier
        if k + 512 >= done
    )
    z = [
        ("d", r["held"]),
        ("full", r["fk"]),
        ("offer", r["offer"]),
        ("boot", r["boot"]),
    ]
    left = max([h] + [b for _, b in z])
    category = "old" if old else "recent"
    if done <= left + 1024:
        category = "small"
    z.extend(
        [(category, done), ("flight", flying), ("fresh" if r["h"] else "no_trace", p)]
    )
    parts = []
    for kind, v in z:
        b = min(v, p)
        if b > h:
            parts.append((h, b, kind))
            h = b
    assert h == p
    return parts, recent_same


def distribute(x, owners, classes):
    cols = (
        "fresh",
        "old",
        "recent",
        "small",
        "flight",
        "d",
        "full",
        "offer",
        "boot",
        "no_trace",
        "unknown",
        "old_same",
    )
    out = {k: np.zeros(len(x), np.int64) for k in cols}
    cp = {k: np.zeros(len(x), np.float64) for k in cols}
    seen = np.zeros(len(x), np.int64)
    for i, p, w, j in owners:
        seen[i] += w
        if j not in classes:
            continue
        parts, same = classes[j]
        now = 0
        for lo, hi, kind in parts:
            a, b = max(lo, p), min(hi, p + w)
            if b <= a:
                continue
            now += b - a
            out[kind][i] += b - a
            cp[kind][i] += (b - a) * (a + b) / 2
            if kind == "old" and same:
                out["old_same"][i] += b - a
                cp["old_same"][i] += (b - a) * (a + b) / 2
        assert now == w
    total = x[:, 2].astype(np.int64)
    assert np.all((seen == total) | (seen == 0))
    out["unknown"] = total - sum(out[k] for k in cols[:-2])
    assert out["unknown"].min() >= 0
    return out, cp


def groups(n, x, owners, c, m, h, ratio, age, lax):
    start, stop = map(
        seconds, Path("stall", n + ".collect.txt").read_text().split()[2:5:2]
    )
    bins = (stop - start) // 60
    sec = x[:, 10] / 1e3
    pos = ((x[:, 0] - start) // 60).astype(int)
    ok = pos < bins
    assert min(pos) >= 0 and pos.max() <= bins
    high = np.bincount(pos, weights=sec)[pos] * ratio > 60
    cls = {j: spans(z, h[z["tid"]], age, lax) for j, z in m.items()}
    out, cp = distribute(x, owners, cls)
    for label, mask in [
        ("high", high & ok),
        ("other", ~high & ok),
        ("all", np.ones(len(x), bool)),
    ]:
        total = x[:, 2]
        time = sec[mask].sum()
        for kind, y in out.items():
            v = y[mask]
            z = sec[mask]
            q = total[mask]
            yield dict(
                run=n,
                age=age,
                overlap="trace" if lax else "shorter",
                group=label,
                kind=kind,
                minutes=len(np.unique(pos[mask]))
                if label != "all"
                else (stop - start) / 60,
                steps=len(z),
                work=int(q.sum()),
                pp0=time,
                tokens=v.sum(),
                pure_s=z[v == q].sum(),
                touched_s=z[v > 0].sum(),
                fraction_s=(z * v / q).sum(),
                context=cp[kind][mask].sum() / v.sum()
                if v.sum() and kind != "unknown"
                else "",
                **c,
            )


def run(r, n, trace):
    base = np.load(r.memo / (n + ".rows.npz"))
    x, owners = base["x"], base["owners"]
    s, h, c = records(n, r, trace)
    print(n, dict(c), file=sys.stderr, flush=True)
    full, small, diag = raw(n, r, x)
    m = assign(n, r, x, owners, s, full, small, diag)
    (ratio,) = [
        float(a["total_required"])
        for a in csv.DictReader(r.ratios.open())
        if a["run"] == n and int(a["proposed_d"]) == 3
    ]
    c["linked_work"] = c.pop("work")
    c["matched"] = len(m)
    for age, lax in [(120, True), (120, False), (60, True), (240, True)]:
        yield from groups(n, x, owners, c, m, h, ratio, age, lax)


def main(r):
    trace = Trace()
    writer = None
    for n in r.names:
        for row in run(r, n, trace):
            if writer is None:
                writer = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(
                {
                    k: round(float(v), 7) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )
        sys.stdout.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for d in ("steps", "memo", "clocks", "routes", "holds", "ratios"):
        p.add_argument(d, type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("names", nargs="+")
    main(p.parse_args())
