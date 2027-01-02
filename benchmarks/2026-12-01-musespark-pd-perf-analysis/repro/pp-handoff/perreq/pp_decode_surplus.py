"""Measure simultaneous open decode slots and waiting work across replicas.

Use TP0 gauge logs with CRI rotation timestamps in ratios/<run>.qq. Allow
each worker to use its local generation queue first, then count how many
slots a hypothetical, instantaneous common pool could fill using only the
observed generation queues. Never carry work to later timestamps. Snapshot
exposure cannot predict the result of rebinding sessions, transferring KV
or admitting work earlier. Do not extrapolate where a gauge is missing.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from pp_busy_ranks import edges, queue


def classify(running, waiting, transfer, cap):
    # Row indices denote time, columns denote independent D workers.
    if running.shape != waiting.shape or running.shape != transfer.shape:
        raise ValueError("inconsistent gauges")
    if np.any((running > cap) | (running < 0) | (waiting < 0) | (transfer < 0)):
        raise ValueError("unexpected queue gauges or wrong Decode batch cap")
    vacant = cap - running
    local = np.minimum(vacant, waiting)
    need = vacant - local
    surplus = waiting - local
    via_peer = np.minimum(need.sum(1), surplus.sum(1))
    unfilled = need.sum(1) - via_peer
    assert np.all(unfilled == np.maximum(0, vacant.sum(1) - waiting.sum(1)))
    return {
        "running": running.sum(1),
        "vacant": vacant.sum(1),
        "local": local.sum(1),
        "peer": via_peer,
        "residual": unfilled,
        "need_with_transfer": (need * (transfer > 0)).sum(1),
        "peer_possible": (via_peer > 0).astype(int),
    }


def exposure(name, p, d, cap, max_age, logs, lo, hi, q):
    workers = [logs[logs[:, 0] == i] for i in range(d)]
    traces = [[lo, hi], np.arange(lo // 10**6 + 1, hi // 10**6 + 1) * 10**6]
    for w in workers:
        if len(w) < 2 or np.any(np.diff(w[:, 1]) < 0):
            raise ValueError("missing or unordered D samples")
        traces.extend([w[:, 1], w[:, 1] + max_age])
    t = np.unique(np.concatenate(traces))
    t = t[(lo <= t) & (t <= hi)]
    weights = np.diff(t) / 1e6
    assert np.all(weights > 0) and abs(weights.sum() - (hi - lo) / 1e6) < 1e-6
    t = t[:-1]
    valid = np.ones(len(t), dtype=bool)
    snapshots = []
    for w in workers:
        i = np.searchsorted(w[:, 1], t, side="right") - 1
        valid &= (i >= 0) & (t - w[i, 1] < max_age)
        snapshots.append(w[i])
    values = np.stack(snapshots, axis=1)
    data = classify(values[:, :, 2], values[:, :, 7], values[:, :, 5], cap)
    depth = q[t // 10**6 - lo // 10**6]
    for group, scope in [
        ("all", np.ones(len(t), dtype=bool)),
        ("5+", depth >= 5),
        ("0-4", (0 <= depth) & (depth < 5)),
    ]:
        use = valid & scope
        if not use.any():
            continue
        observed = weights[use].sum()
        row = dict(
            name=name,
            P=p,
            D=d,
            cap=cap,
            queue=group,
            age_ms=max_age // 1000,
            seconds=round(weights[scope].sum(), 6),
            observed=round(observed, 6),
        )
        for k, x in data.items():
            row[k + "_s"] = round(np.dot(weights[use], x[use]), 6)
        assert abs(row["running_s"] + row["vacant_s"] - d * cap * observed) <= 2e-6
        assert (
            abs(
                row["vacant_s"]
                - sum(row[k + "_s"] for k in ("peer", "local", "residual"))
            )
            <= 3e-6
        )
        yield row


def main():
    x = argparse.ArgumentParser(description=__doc__)
    x.add_argument("out", type=Path)
    x.add_argument("name")
    x.add_argument("--prefills", type=int, default=1)
    x.add_argument("--decodes", type=int, default=2)
    x.add_argument("--cap", type=int, default=4)
    a = x.parse_args()
    p, d = a.prefills, a.decodes
    raw = np.loadtxt(Path("ratios", a.name + ".qq"), dtype=np.int64)
    assert set(raw[:, 0]) == set(range(d)) and raw.shape[1] == 8
    lo, hi = edges(a.name)
    sample = np.array([queue(a.name, lo // 10**6, hi // 10**6, i) for i in range(p)])
    q = np.where(sample.min(0) < 0, -1, sample.sum(0))
    with a.out.open("w") as f:
        writer = None
        for age in (500000, 1000000, 2000000):
            for row in exposure(a.name, p, d, a.cap, age, raw, lo, hi, q):
                if writer is None:
                    writer = csv.DictWriter(
                        f, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    main()
