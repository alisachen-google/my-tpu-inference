"""Twelve-in-flight sensitivity to smaller first chunks, keeping all query work.

Keep every other row unchanged. In one stress case, insert the deferred work
immediately before the next observed continuation. In a second case, fold
all of it into that continuation where a full step permits it. These are
conditional device replays. The real scheduler can change joins and arrivals.
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sglang_tpu.pp_chunks import StepCostModel


def step_cost(c, rows):
    n = sum(w for p, w in rows)
    return (
        c.step_ms(
            -(-n // 1024) * 1024,
            sum(p * w for p, w in rows),
            sum(w * w for p, w in rows),
        )
        / 1000
    )


def cap(c, peers, pre, rem):
    size = sum(v for t, v in peers)
    rv = c.chunk(
        pre,
        rem,
        size,
        sum(t * v for t, v in peers),
        sum(v * v for t, v in peers),
        8192,
        sum(c.pairs(v, t) for t, v in peers),
    )
    room = 8192 - sum(-(-v // 256) * 256 for t, v in peers)
    return min(room, rv if rv == rem else rv // 256 * 256)


def forward(ends, svc, lag, edits, insert, anchor):
    state = [list(t) for t in ends[:12]]

    def run(cost, delay, key=None):
        prev = state[-1]
        t = max(prev[0], state[-12][-1]) + delay[0] + cost[0]
        if key is not None and anchor:
            t = max(t, ends[key, 0] - svc[key, 0] + cost[0])
        cur = [t]
        for j in range(1, 8):
            t = max(t, prev[j]) + delay[j] + cost[j]
            cur.append(t)
        state.append(cur)

    for i in range(12, len(svc)):
        run(edits.get(i, svc[i]), lag[i], i)
        for extra, d in insert.get(i, []):
            run(extra, d)
    return state[-1][-1] - ends[-1, -1]


def replay(name, geometry, out, table):
    dev = np.load(out / (name + ".pp.npz"))
    ends, svc, lag = map(dev.get, ["ends", "cost", "lag"])
    assert np.all(svc > 0) and np.all(lag >= 0)
    assert abs(forward(ends, svc, lag, {}, {}, False)) < 1e-7
    a = np.load(geometry / (name + ".rows.npz"))
    x = a["x"]
    steps = defaultdict(list)
    for i, p, w, k in a["owners"].tolist():
        steps[i].append((p, w, k))
    buckets = list(range(1024, 8193, 1024))
    c = StepCostModel(
        buckets,
        dict(zip(buckets, a["ladder"])),
        float(a["slope"]),
        300.0,
        1024,
        (327932, 64, 512),
        True,
    )
    scores = np.array(
        [
            step_cost(c, [(p, w) for p, w, k in steps[i]])
            if i in steps and len(steps[i]) == x[i, 1]
            else np.nan
            for i in range(len(x))
        ]
    )
    ratio = np.nanmedian(svc / scores[:, None], axis=0)
    busy = np.median(lag[x[:, 5] >= 5], axis=0)
    keys = [e for e in table if e["job"] == name and e["robust"]]
    assert len(set(e["step"] for e in keys)) == len(keys)
    for mode in ("skip", "dedicated", "merge"):
        edits = {}
        insert = defaultdict(list)
        count = 0
        deferred = 0
        served = 0
        peers_changed = 0
        for u in keys:
            i = int(u["step"])
            w = int(u["observed"])
            p = int(u["prefix"])
            new = int(u["hi"])
            need = int(u["need"])
            (row,) = [r for r in steps[i] if r[:2] == (p, w)]
            tag = row[2]
            (nxt,) = [r for r in steps[i + 1] if r[2] == tag]
            assert nxt[0] == p + w and len(steps[i + 1]) == x[i + 1, 1]
            others = [(t, v) for t, v, k in steps[i] if k != tag]
            assert i not in edits and (new > 0 or others)
            edits[i] = svc[i] * (
                step_cost(c, others + ([(p, new)] if new else [])) / scores[i]
            )
            left = w - new
            deferred += left
            if mode == "skip":
                continue
            later = [(t, v) for t, v, k in steps[i + 1] if k != tag]
            cont = nxt[1] + left
            if mode == "merge" and cont <= cap(c, later, p + new, need - new):
                assert i + 1 not in edits
                edits[i + 1] = svc[i + 1] * (
                    step_cost(c, later + [(p + new, cont)]) / scores[i + 1]
                )
                served += left
                count += 1
                peers_changed += int(bool(later))
                continue
            while left:
                take = min(left, cap(c, [], p + new, need - new))
                assert take > 0 and take % 256 == 0
                insert[i].append((step_cost(c, [(p + new, take)]) * ratio, busy))
                served += take
                new += take
                left -= take
        if mode != "skip":
            assert served == deferred
        delta = sum((v[0] - svc[i, 0]) for i, v in edits.items()) + sum(
            cost[0] for batch in insert.values() for cost, delay in batch
        )
        print(
            name,
            mode,
            "n",
            len(keys),
            "delayed",
            deferred,
            "merged",
            count,
            "peers",
            peers_changed,
            "extra",
            sum(map(len, insert.values())),
            "pp0_s",
            round(float(delta), 4),
            "total_s",
            *[
                round(float(forward(ends, svc, lag, edits, insert, e)), 4)
                for e in (False, True)
            ],
            flush=True,
        )


if __name__ == "__main__":
    geometry, out = map(Path, sys.argv[1:])
    table = np.genfromtxt(
        out / "budget.csv", delimiter=",", names=True, dtype=None, encoding=None
    )
    for name in sorted(set(table["job"])):
        replay(name, geometry, out, table)
