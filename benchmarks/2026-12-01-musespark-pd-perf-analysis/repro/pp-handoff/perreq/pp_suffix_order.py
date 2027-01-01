"""Replay one prefill choice against the same peer with a D prefix discount.

Use pp_prefill_demand extracts and two trusted serving trees. A replay is
conditioned on a matched first admission and a head consistent with LPF.
Only prefix registrations and reports before that admission affect the
decision. The history stays fixed. Availability of other turns remains a
proxy because their host storage barriers are not directly observable.
The post-admission measurements describe the original schedule only.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pp_prefill_demand import queue
from pp_reports_replay import load, snapshot


def users(x, col, page):
    rank = np.argsort(np.argsort(x[:, col], kind="stable"), kind="stable")
    rows = []
    for i, r in enumerate(x):
        p = int(r[7])
        held = ((p + page - 1) // page) * page - int(r[11])
        if not 0 <= held <= p or held % page:
            raise ValueError("invalid hold")
        rows.append(
            SimpleNamespace(
                arrival_seq=int(rank[i]),
                origin_input_ids=range(p),
                index=i,
                start_send_idx=held,
                disagg_decode_prefix_len=held,
                _pd_victim_decode_peer=(1, {0: "D" + str(int(r[0]))}),
            )
        )
    return rows


def choose(policy, service, waiting, key, penalty):
    ordered = sorted(waiting, key=key)
    vote = service.propose(waiting, key, penalty)
    if vote is not None:
        pair = policy.receive({vote: False})
        assert policy.apply(ordered, pair)
    return ordered[0].index


def exposure(q, cap, start, stop, age):
    """Attribute elapsed time to the last fresh gauge, never to a future one."""
    ticks = q[:, 0]
    left = max(0, int(ticks.searchsorted(start)) - 1)
    right = int(ticks.searchsorted(stop))
    out = np.zeros(4)
    for i in range(left, right):
        t, run, _, tr, ready = q[i, :5]
        until = ticks[i + 1] if i + 1 < len(q) else stop
        mass = max(0, min(until, stop, t + age) - max(start, t))
        if run >= cap:
            out[0] += mass
        elif ready == 0 and tr > 0:
            out[1] += mass
        else:
            out[2] += mass
    out[3] = stop - start - out[:3].sum()
    assert out[3] >= -1.0e-6
    return out


def analyze(path, policies, params):
    with np.load(path) as z:
        x = z["x"]
        g = [z["q0"], z["q1"]]
    caps = {int(q[:, 1].max()) for q in g}
    if len(caps) != 1:
        raise ValueError("ambiguous cap")
    cap = caps.pop()
    reports = snapshot(x, g, cap, params.age)
    stages, penalty = params.stages, params.penalty
    seq = {"route": 1, "offer": 2, "bootstrap": 3}[params.order]
    models = [
        (p, p.DecodeService(stages), users(x, seq, params.page)) for p in policies
    ]

    def key(req):
        return True, req.arrival_seq * penalty - len(req.origin_input_ids)

    # Recover strictly previous observations for decision quality labels.
    clocks = [[queue(q, x[:, 6] + dt, params.age) for q in g] for dt in (0, 1, 3)]
    events = sorted((r[col], col, i) for i, r in enumerate(x) for col in (3, 4))
    lo = x[:, 1].min() + params.trim
    hi = x[:, 1].max() - params.trim
    matched = np.flatnonzero((x[:, 6] > x[:, 3]) & (x[:, 6] >= lo) & (x[:, 6] < hi))
    j = 0
    taken = set()
    for h in matched[np.argsort(x[matched, 6], kind="stable")]:
        now = x[h, 6]
        while j < len(events) and events[j][0] < now:
            _, boundary, k = events[j]
            for _, service, requests in models:
                if boundary == 3:
                    service.bootstrap(requests[k], reports[k])
                else:
                    service.checkpoint(requests[k])
            j += 1
        candidates = np.flatnonzero((x[:, 3] < now) & (x[:, 6] > now + params.margin))
        if not len(candidates):
            continue
        ref = models[0][2]
        if min(key(ref[i]) for i in candidates) < key(ref[h]):
            continue
        indices = [h, *candidates]
        indices.sort(key=lambda k: ref[k].arrival_seq)
        a, b = [
            choose(p, s, [requests[i] for i in indices], key, penalty)
            for p, s, requests in models
        ]
        rec = {
            "changed": a != b,
            "cross": bool(a != h),
            "code": path.name.split(".")[0],
        }
        if a == b:
            yield rec
            continue
        r = int(x[b, 0])
        assert x[a, 0] == r
        assert dict(models[1][1].reports)[f"D{r}"] < 0
        assert models[1][1].prefix_pair == (ref[h].arrival_seq, ref[b].arrival_seq)
        assert 0 <= key(ref[b])[1] - key(ref[h])[1] <= 4 * stages * penalty
        unsent = [
            len(ref[i].origin_input_ids) - ref[i].disagg_decode_prefix_len
            for i in (a, b)
        ]
        assert 2 * unsent[1] <= unsent[0]
        for tag, label in zip(("vacant", "plus1", "plus3"), clocks):
            seen, (run, _, tr, ready) = label[r]
            rec[tag] = (
                int(run[h] < cap and ready[h] == 0 and tr[h] > 0) if seen[h] else None
            )
        rec.update(
            disjoint=not taken.intersection((int(a), int(b))),
            earlier=float(x[b, 6] - now),
            send_delta=int(unsent[1] - unsent[0]),
            new_delta=int(x[b, 8] - x[a, 8]),
            host_delta=int(x[b, 10] - x[a, 10]),
            issue_delta=float((x[b, 4] - x[b, 6]) - (x[a, 4] - x[a, 6])),
            token_delta=float((x[b, 5] - x[b, 6]) - (x[a, 5] - x[a, 6])),
            behind=int(ref[b].arrival_seq - ref[a].arrival_seq),
        )
        for label, idx in (("old", a), ("new", b)):
            row = x[idx]
            rec[label] = [
                float(v)
                for v in (
                    row[4] - row[6],
                    row[5] - row[4],
                    *exposure(g[r], cap, row[4], row[5], params.age),
                    row[7],
                    row[8],
                    row[9],
                    row[10],
                    row[11],
                    row[6] - row[3],
                )
            ]
        if rec["disjoint"]:
            taken.update((int(a), int(b)))
        yield rec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("before", "after"):
        p.add_argument(k, type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--trim", type=float, default=60)
    p.add_argument("--age", type=float, default=0.5)
    p.add_argument("--margin", type=float, default=0.05)
    p.add_argument("--order", choices=("route", "offer", "bootstrap"), default="route")
    p.add_argument("--penalty", type=int, default=4096)
    p.add_argument("--stages", type=int, default=8)
    p.add_argument("--page", type=int, default=256)
    a = p.parse_args()
    assert min(a.stages, a.page, a.penalty, a.age) > 0 and min(a.trim, a.margin) >= 0
    models = [load(t) for t in (a.before, a.after)]
    for f in a.paths:
        for r in analyze(f, models, a):
            print(json.dumps(r, separators=(",", ":")))


if __name__ == "__main__":
    main()
