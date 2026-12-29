"""Assess the PP kernel pilot on equal work and on its actual migration pattern.

Run in the strict-rank analysis directory with ewave29, the original logs,
the one-second storesize replay, and MiniLB modules from #45 or #45 + #47.
This compares profiles in separate 900 s windows of the same UTC hour.
"""

import os
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from miss_ledger29 import analyze
from opposite29 import clockstreams, load, probe
from paired_recency import history
from rehome_chain29 import recheck, spills, stores
from rowfit29 import model, resolve
from target_mix import extract
from top_cost29 import join_keys, pairs, times
from turn_eviction import checked, events, prior_rows, routes


def read(name):
    log = Path(os.environ["BASE"], "stall", name + ".prefill.gz")
    x, prefix, _, options = resolve("ewave29/" + name, log)
    ladder, slope = model(log)
    bucket = np.ceil(x[:, 2] / 1024).astype(int) - 1
    assert np.array_equal((bucket + 1) * 1024, x[:, 9])
    lo, hi = np.zeros((2, len(x)))
    for i, variants in options.items():
        vals = {sum(n * (p + n / 2) for p, n, _ in batch) for batch in variants}
        lo[i] = min(vals)
        hi[i] = max(vals)
    assert np.all(x[:, 10:18] > 0) and np.all(lo > 0)
    turns, _ = extract(name + ".r28")
    return SimpleNamespace(
        name=name,
        x=x,
        prefix=prefix,
        options=options,
        w=lo,
        hi=hi,
        bucket=bucket,
        ladder=np.array(ladder),
        slope=slope,
        turns=turns,
    )


def matched(a, b, band=1, work=1, deep=False):
    def groups(y):
        cells = defaultdict(list)
        for i in np.flatnonzero(y.w == y.hi):
            if y.x[i, 1] != 1 or y.prefix[i] < 0:
                continue
            n = y.x[i, 2]
            if deep and (y.prefix[i] < 524288 or n != 2048):
                continue
            cells[
                (y.bucket[i], (n - 1) // band, int(y.w[i] // work), y.x[i, 4] > 0)
            ].append(i)
        return cells

    keys = [groups(y) for y in (a, b)]
    shared = keys[0].keys() & keys[1].keys()
    weights = {k: min(len(keys[0][k]), len(keys[1][k])) for k in shared}
    assert weights
    print(
        "bands, deep, cells, weight",
        band,
        work,
        deep,
        len(weights),
        sum(weights.values()),
    )
    for y, c in zip((a, b), keys):
        ranks = y.x[:, 10:18]
        vec = np.column_stack(
            [ranks[:, 0], ranks.mean(1), ranks.max(1), y.x[:, 2], y.w * a.slope]
        )
        m = sum(weights[k] * np.mean(vec[c[k]], axis=0) for k in shared) / sum(
            weights.values()
        )
        print(
            y.name,
            "first, average, max, tokens, work at baseline slope",
            *(round(float(v), 4) for v in m),
        )


def budget(a, b):
    for y in a, b:
        t = y.x[:, 0]
        d = y.x[:, 10] / 1000
        gaps = np.diff(t) - d[:-1]
        print(
            y.name,
            "PP0 seconds, gaps, scheduled tokens, client fresh",
            round(d.sum(), 4),
            round(gaps.sum(), 4),
            int(y.x[:, 2].sum()),
            sum(q.new for q in y.turns.values()),
        )
        for m in (a, b):
            linear = m.ladder[y.bucket].sum() / 1000
            lo, hi = [w.sum() * m.slope / 1000 for w in (y.w, y.hi)]
            print(
                "under",
                m.name,
                "linear, attention, predicted total bounds",
                *(round(v, 4) for v in (linear, lo, hi, linear + lo, linear + hi)),
            )
    joint = set(a.turns) & set(b.turns)
    equal = [k for k in joint if a.turns[k].output == b.turns[k].output]
    costs = sorted(
        [((pairs(b.turns[k]) - pairs(a.turns[k])) * a.slope / 1000, k) for k in equal],
        reverse=True,
    )
    print(
        "joint, equal length, net extra tokens, modeled attention seconds",
        len(joint),
        len(equal),
        sum(b.turns[k].new - a.turns[k].new for k in equal),
        round(sum(v for v, k in costs), 3),
    )
    _, ids = join_keys(b.name)
    measure = times(b.x, b.prefix, b.options)
    for cost, k in costs[:4]:
        q = b.turns[k]
        old = a.turns[k]
        print(
            "prompt, extra tokens, attention, measured steps",
            q.prompt,
            q.new - old.new,
            round(cost, 3),
            measure([ids[k]], old.prompt - old.new),
        )
    print("two largest together", measure([ids[k] for _, k in costs[:2]]))
    return [k for _, k in costs[:4]]


def positions(y):
    f = Path(y.name + ".r28")
    folder = Path("ex29-final-events") / y.name
    by_start = routes(f, folder / "router.log")
    _, prev = history(f)
    prior = prior_rows(f)
    rooms, _, _ = events(folder)

    def get(k):
        q = y.turns[k]
        old = prior[prev[k][0]]
        then, now = by_start.get(old.start), by_start.get(q.start)
        if not then or not now:
            return None
        record = checked(by_start, rooms, q, 256)
        if not record or not record[1].get("bootstrap"):
            return None
        o, i, a = [record[1][z] for z in ("store_offer", "bootstrap", "admit")]
        if not o["time"] <= i["time"] <= a["time"] <= q.start + q.ttft + 0.001:
            return None
        return old, then, now, o, i

    return get


def route_audit(a, b, focus):
    details = analyze(b.name)
    run = load(b.name)
    streams = clockstreams(run, b.name)
    replay = probe(run, streams, 47520, 495, 0, 0)
    snapshot = stores(Path("ex29-final-events") / b.name)
    for y in a, b:
        find = positions(y)
        for k in focus:
            q = y.turns[k]
            old, then, now, o, i = find(k)
            print(
                y.name,
                "prompt, fresh, TTFT, prior prompt, age, same, offered, recalled",
                q.prompt,
                q.new,
                round(q.ttft, 3),
                old.prompt,
                round(q.start - old.start, 2),
                then["decision"] == now["decision"],
                int(o["offered_pages"]) * 256,
                i["recalled"],
            )
    find = positions(b)
    c = Counter()
    for k, v in details.items():
        if not v.prev:
            continue
        row = find(k)
        if not row:
            continue
        old, then, now, o, i = row
        c["matched"] += 1
        if then["decision"] == now["decision"]:
            continue
        c["moves"] += 1
        if now["rejection"] != "primary:load":
            continue
        ok, home, peer = spills(dict(now["sampled_references"]), then["decision"])
        if not ok:
            continue
        c["verified"] += 1
        age = v.q.start - old.start
        stay = recheck(v.q.prompt, old.prompt, age, home, peer)
        current, before, after = replay[v.room]
        offer = min(before[1], after[1]) * 256
        if k in focus:
            print(
                "migration, loads, gate retains, both offers, prior write, strict",
                v.q.prompt,
                round(home),
                round(peer),
                stay,
                before,
                after,
                snapshot(v, v.before),
                v.strict,
            )
        if not stay:
            continue
        assert max(abs(current[j] - current[j + 2]) for j in range(2)) <= 1
        assert (
            o["room"] == v.room
            and int(o["offered_pages"]) == 0
            and i["recalled"] == "0"
        )
        c["retained"] += 1
        gain = min(offer, v.q.prompt - 1) - (v.q.prompt - v.q.new)
        if gain >= 2048:
            c["larger"] += 1
            c["extra"] += gain
            if v.strict:
                c["extra_strict"] += gain
    print("independent decisions", dict(c))


if __name__ == "__main__":
    a, b = read("ex29-ppo80-1"), read("ex29-ppk80-1")
    matched(a, b)
    matched(a, b, deep=True)
    matched(a, b, 256, 2**24)
    focus = budget(a, b)
    route_audit(a, b, focus)
