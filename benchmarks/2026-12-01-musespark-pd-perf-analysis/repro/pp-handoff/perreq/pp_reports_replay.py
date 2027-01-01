"""Bounded LPF admission decisions and future queue states on paired D traces.

Read private .demand.npz files built by pp_prefill_demand. Load stage_service
only from a trusted checkout. Use each decoder's last preceding queue gauge at
the time of its store offer as a proxy for a transmitted report. Make it
visible only after the producer sees the bootstrap. Never feed later gauges
or outcome labels into the policy. An admission order is approximated from
route order. Storage barriers and co-launches are not fully observed, and
the recorded queue trajectory already reflects the original decisions. This
is a directional check of the signal, not an end-to-end prediction.
"""

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pp_admission_signal import opportunities, window
from pp_prefill_demand import queue


def load(root):
    path = root / "sglang_tpu/disaggregation/decode_dram_offload/stage_service.py"
    spec = importlib.util.spec_from_file_location("service", path)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    return policy


def snapshot(x, q, cap, age):
    reports = [None] * len(x)
    for rank in (0, 1):
        idx = np.flatnonzero(x[:, 0] == rank)
        valid, (run, _, _, ready) = queue(q[rank], x[idx, 2], age)
        for i, n in zip(idx[valid], (run + ready - cap)[valid]):
            reports[i] = int(n)
    return reports


def proposals(policy, x, examples, reports, stages, penalty, margin):
    # Use one arrival number per row. Apply strictly earlier bootstrap and
    # checkpoint events, and treat overlapping first admissions as ties.
    arrival = np.argsort(np.argsort(x[:, 1], kind="stable"), kind="stable")
    users = [
        SimpleNamespace(
            arrival_seq=int(i),
            origin_input_ids=range(int(row[7])),
            _pd_victim_decode_peer=(1, {0: "D" + str(int(row[0]))}),
        )
        for i, row in zip(arrival, x)
    ]

    def key(req):
        return True, penalty * req.arrival_seq - len(req.origin_input_ids)

    events = sorted((r[col], col, i) for i, r in enumerate(x) for col in (3, 4))
    j = 0
    service = policy.DecodeService(stages)
    idx = {tuple(r): i for i, r in enumerate(x)}
    assert len(idx) == len(x)
    usable = np.zeros(len(examples), bool)
    swap = np.zeros(len(examples), int)
    for pos in np.argsort(examples[:, 6], kind="stable"):
        head = examples[pos]
        t = head[6]
        while j < len(events) and events[j][0] < t:
            _, col, k = events[j]
            if col == 4:
                service.checkpoint(users[k])
            elif reports is None:
                service.bootstrap(users[k])
            else:
                service.bootstrap(users[k], reports[k])
            j += 1
        other = np.flatnonzero(
            (x[:, 0] != head[0]) & (x[:, 3] < t) & (x[:, 6] > t + margin)
        )
        order = [users[idx[tuple(head)]]] + [users[i] for i in other]
        if len(order) < 2:
            continue
        chosen = order[0]
        order.sort(key=key)
        if order[0] is not chosen:
            continue
        if key(order[1])[1] - key(chosen)[1] > 4 * stages * penalty:
            continue
        usable[pos] = True
        msg = service.propose(order, key, penalty)
        if msg is None:
            continue
        pair = policy.receive({msg: False})
        assert policy.apply(order, pair) and order[0] is not chosen
        assert order[0]._pd_victim_decode_peer != chosen._pd_victim_decode_peer
        assert 0 <= key(order[0])[1] - key(chosen)[1] <= 4 * stages * penalty
        swap[pos] = int(2 * head[0] - 1)
    return usable, swap


def score(path, policy, age, margin, stages, penalty):
    with np.load(path) as z:
        x = z["x"]
        q = [z["q0"], z["q1"]]
    caps = {int(g[:, 1].max()) for g in q}
    assert len(caps) == 1
    cap = caps.pop()
    reports = snapshot(x, q, cap, age)
    i = opportunities(x, 60, margin)
    t = i[:, 6]
    if not len(i):
        return
    valid, old = proposals(policy, x, i, None, stages, penalty, margin)
    same, new = proposals(policy, x, i, reports, stages, penalty, margin)
    assert np.array_equal(valid, same)
    for h in (0, 1, 3, 5, 8):
        seen, y = window(q, t + h, cap, age, False)
        for name, signal in [("history", old), ("report", new)]:
            pick = seen & valid & (signal != 0)
            yes = int((pick & (signal * y > 0)).sum())
            no = int((pick & (signal * y < 0)).sum())
            yield dict(
                name=path.name.split(".")[0],
                delay=h,
                rule=name,
                n=len(x),
                reports=sum(v is not None for v in reports),
                eligible=int((valid & seen).sum()),
                swap=int(pick.sum()),
                hit=yes,
                miss=no,
                gain=yes - no,
                changed=int((valid & seen & (old != new)).sum()),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--age", type=float, default=0.5)
    p.add_argument("--margin", type=float, default=0.05)
    p.add_argument("--stages", type=int, default=8)
    p.add_argument("--penalty", type=int, default=4096)
    a = p.parse_args()
    assert min(a.stages, a.age, a.penalty) > 0 and a.margin >= 0
    module = load(a.source)
    for path in a.paths:
        for row in score(path, module, a.age, a.margin, a.stages, a.penalty):
            print(json.dumps(row), flush=True)
