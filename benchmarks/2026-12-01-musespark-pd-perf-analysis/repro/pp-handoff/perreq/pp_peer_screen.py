"""Compare the original D with the destination at the recorded soft gate.

Only aggregate statistics may be published. The footprint is estimated
from the preceding logged prompt, with the configured default half-life.
It is not an inference of server prefix length. Use state observed before
each decision, without altering the subsequent recorded trajectory.
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from pp_route_bracket import bounded_routes
from target_mix import extract


def before(q, stamps):
    ix = np.searchsorted(q[:, 1], stamps, side="left") - 1
    sample = q[ix]
    ok = (ix >= 0) & (stamps - sample[:, 1] <= 500000)
    return ok, sample


def history(profile, log, rows, routes):
    turns, err = extract(profile)
    assert not err
    lookup = bounded_routes(profile, log, include_time=True)
    ids = {}
    past = {}
    addresses = {}
    for t in sorted(turns.values(), key=lambda x: x.start):
        d = lookup[t.start]
        key = d["key"]
        stamp = d["decision_ns"] / 1.0e3
        prior = past.get(key)
        prev = recent = 0.0
        if prior:
            when, where, p = prior
            assert stamp >= when and d["policy"] != "fallback_no_affinity"
            if where != d["decision"]:
                assert d["policy"] == "fallback_overloaded"
            prev = p
            recent = p * 2 ** (-(stamp - when) / 180e6)
        past[key] = (stamp, d["decision"], t.prompt)
        ident = (round(t.end * 1.0e6), t.prompt, t.output)
        assert ident not in ids
        ids[ident] = (
            prev,
            recent,
            t.ttft,
            stamp,
            t.start * 1.0e6,
            addresses.setdefault(key, len(addresses)),
        )
    result = []
    for row, rec in zip(rows, routes, strict=True):
        info = ids.pop((round(row[2]), row[3], row[4]))
        assert abs(info[3] - rec[1]) < 0.5
        result.append(info)
    assert not ids
    return np.array(result)


def gather(n, folder, queue, events):
    (f,) = folder.glob(n + ".*.probe.npz")
    data = json.loads((folder / (n + ".both")).read_bytes())
    r = np.array(data["routes"])
    rows = np.array([x[:6] for x in data["rows"]])
    actual = rows[:, 5]
    diag = np.load(f)
    steps = diag["probe"]
    counts = diag["report"]
    hit = steps[:, :, :, 0]
    i = np.arange(len(r))
    dst = r[:, 0].astype(int)
    h = hit[i, dst]
    total = (rows[:, 3] + 255) // 256
    assert np.all(total - h[:, 5] == counts[:, 0])
    m = r[:, 2] == 1
    orig = np.where(m, 1 - dst, dst)
    keep = hit[i, orig]
    peer = hit[i, 1 - orig]
    rq = history(Path("perreq") / (n + ".jsonl"), events / n / "router.log", rows, r)
    samples = np.loadtxt(queue / (n + ".qq"), dtype=np.int64)
    both = [before(samples[samples[:, 0] == side], r[:, 1]) for side in (0, 1)]
    good = both[0][0] & both[1][0]
    q = np.stack([d[1] for d in both], axis=1)
    old = q[i, orig]
    new = q[i, 1 - orig]
    # Queue before preallocation may contain handshakes. Running,
    # transfer and ready are disjoint in the accounting approximation.
    load = lambda a: a[:, 2] + a[:, 4] + a[:, 5] + a[:, 7]
    qdiff = load(old) - load(new)
    post = (old[:, 2] + old[:, 7]) - (new[:, 2] + new[:, 7])
    wait = old[:, 4] - new[:, 4]
    edge = keep[:, 0] - peer[:, 0]
    right = keep[:, 1] - peer[:, 1]
    size = rows[:, 3]
    result = dict(
        sid=rq[:, 5],
        start=rq[:, 4],
        policy=r[:, 2],
        old=r[:, 3],
        new=r[:, 4],
        age=r[:, 5],
        p=size,
        ok=counts[:, 0] == actual,
        exact=(total - h[:, 1]) == actual,
        admit=actual,
        first=counts[:, 1],
        full=counts[:, 4],
        swa=counts[:, 5],
        prev=rq[:, 0],
        recent=rq[:, 1],
        ttft=rq[:, 2],
        etime=(rows[:, 0] - r[:, 1]) / 1.0e6,
        snapshot=good,
        count=qdiff,
        waiting=wait,
        active=post,
        orig_held=keep[:, 0],
        peer_held=peer[:, 0],
        edge=edge,
        right=right,
        one=keep[:, 2] - peer[:, 2],
        five=keep[:, 3] - peer[:, 3],
        thirty=keep[:, 4] - peer[:, 4],
        here_free=old[:, 4] == 0,
        peer_free=new[:, 4] == 0,
        strict=(old[:, 4] > 0) & (new[:, 4] == 0) & (post > 0),
        inverted=rows[:, 0] < r[:, 1],
    )
    return result


def candidates(y):
    # Screening only; changes to the gate do not contaminate the observations.
    a, b, age = [y[k] for k in ("old", "new", "age")]
    move = y["policy"] == 1
    sticky = y["policy"] == 0

    def gate(load, ratio=1.25, cooldown=60.0, cost=0.0):
        return (
            (age >= cooldown)
            & (load >= 1.0e6)
            & (load > ratio * b + cost)
            & ((load - b) >= 5.0e5 + cost)
        )

    assert np.all(gate(a) == move)
    yield "moved", move
    yield "sticky", sticky
    yield "first", y["policy"] == -1
    yield "kept_large", sticky & (y["admit"] >= 256)
    for ratio in (1.26, 1.28, 1.30, 1.40, 1.50):
        yield "ratio" + str(round(100 * ratio)), move & ~gate(a, ratio=ratio)
    yield "long_cd", move & ~gate(a, cooldown=120.0)
    yield "short_cd", sticky & gate(a, cooldown=15.0)
    yield "more_moves", sticky & gate(a, ratio=1.15)
    reuse = np.minimum(y["p"], y["recent"])
    cost_gate = (
        (age >= 60.0)
        & (a >= 1.0e6)
        & (a > 1.25 * (b + reuse))
        & ((a - b - reuse) >= 5.0e5)
    )
    yield "price145", move & ~cost_gate
    yield "price145_only", move & ~cost_gate & gate(a, ratio=1.30)
    yield "ratio_without_price145", move & cost_gate & ~gate(a, ratio=1.30)
    for name, amount in [
        ("self", 0.5 * y["recent"]),
        ("self_live", 0.5 * np.minimum(y["p"], y["recent"])),
        ("increment", np.minimum(y["p"], y["recent"])),
        ("all", 1.5 * y["recent"]),
        ("prompt", y["p"]),
    ]:
        take = move & ~(
            gate(a, cost=amount) if name == "increment" else gate(a - amount)
        )
        yield name, take
        if name in ("self", "increment"):
            yield name + "_only", take & gate(a, ratio=1.30)
            yield "ratio_without_" + name, move & ~take & ~gate(a, ratio=1.30)


def aggregate(y, take):
    use = take & y["ok"]
    timed = use & y["snapshot"]
    q = lambda x: round(float(x), 6)
    avg = lambda x: q(np.mean(x)) if len(x) else ""
    pct = lambda x, v: q(np.quantile(x, v)) if len(x) else ""
    count = lambda u: int(np.sum(u))
    add = lambda k: int(y[k][use].sum())
    other = y["edge"][use]
    same = use & ~y["inverted"]
    return dict(
        n=count(take),
        n_exact=count(use),
        seen=count(timed),
        ninverted=count(use & y["inverted"]),
        at_least_256=count(other >= 256),
        favours_home=count(other > 0),
        favours_peer=count(other < 0),
        received=add("admit"),
        first_seen=add("first"),
        evict_full=add("full"),
        evict_swa=add("swa"),
        home=add("orig_held"),
        peer=add("peer_held"),
        diff=add("edge"),
        entry=add("right"),
        one=add("one"),
        five=add("five"),
        thirty=add("thirty"),
        no_inverse=count(same),
        diff_no_inverse=int(y["edge"][same].sum()),
        ttft_median=pct(y["ttft"][use], 0.5),
        prefill_admission=pct(y["etime"][use], 0.5),
        n_lower=count(timed & (y["count"] <= 0)),
        n_higher=count(timed & (y["count"] > 0)),
        n_pre=count(timed & (y["waiting"] > 0)),
        n_ready=count(timed & (y["active"] > 0)),
        delta_q=avg(y["count"][timed]),
        delta_pre=avg(y["waiting"][timed]),
        delta_ready=avg(y["active"][timed]),
        n_tight=count(timed & y["strict"]),
        home_no_queue=count(timed & y["here_free"]),
        median_load_gap=pct((y["old"] - y["new"])[use], 0.5),
        exact_at_entry=count(use & y["exact"]),
        diff_tight=int(y["edge"][timed & y["strict"]].sum()),
    )


def run(folder, queue, events, names, private):
    pooled = defaultdict(list)
    for n in names:
        y = gather(n, folder, queue, events)
        if private is not None:
            np.savez_compressed(private / (n + ".gate.npz"), **y)
        pooled["all"].append(y)
        pooled["hour" if len(y["p"]) > 6000 else "short"].append(y)
        for label, mask in candidates(y):
            yield dict(run=n, test=label, **aggregate(y, mask))
    for name, ys in pooled.items():
        y = {k: np.concatenate([z[k] for z in ys]) for k in ys[0]}
        for label, mask in candidates(y):
            yield dict(run=name, test=label, **aggregate(y, mask))


if __name__ == "__main__":
    writer = None
    for r in run(
        *map(Path, sys.argv[1:4]),
        sys.argv[5:],
        Path(sys.argv[4]) if sys.argv[4] != "-" else None,
    ):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=r, lineterminator="\n")
            writer.writeheader()
        writer.writerow(r)
