"""Join anonymous close client completions and starts to PJRT turnovers.

A routed client event and a row event must be mutual single candidates in
the stated window. This temporal join is not a request ID or a causal test.
"""

import argparse
from pathlib import Path
import numpy as np
from host_turnover90 import FIELDS
from phase_tail30 import route_index
from target_mix import extract
from turn_eviction import routes


def near(events, clients, window):
    if (
        window <= 0
        or not np.isfinite(window)
        or any(not np.all(np.diff(x) >= 0) for x in (events, clients))
    ):
        raise ValueError("ordered timestamps and positive window required")

    def count(t, v):
        a = t.searchsorted(v - window, "left")
        return a, t.searchsorted(v + window, "right") - a

    left, n = count(clients, events)
    rev, m = count(events, clients)
    valid = np.flatnonzero(n == 1)
    ix = valid[m[left[valid]] == 1]
    assert np.array_equal(ix, rev[left[ix]])
    return ix, left[ix]


def joined(name, role, cache, host, clients, w):
    x = np.load(cache / (name + "." + role + ".cycle86.npy"), mmap_mode="r")
    keep = (host["depth"] >= 1) & (host["worker"] == int(role == "decode2"))
    ts = host["t"][keep]
    i = x[:, 0].searchsorted(ts)
    ok = (i < len(x) - 2) & (x[i.clip(max=len(x) - 1), 0] == ts)
    j = np.flatnonzero(ok)
    j = j[np.argsort(ts[j])]
    i = i[j]
    if not (np.diff(i) > 0).all():
        raise ValueError("duplicated time on D workers")
    track = host["metrics"][keep][j]
    finish = x[i, 0]
    join = x[i + 2, 0]
    # Other row changes can compete with this pair. Include all candidates.
    last, first, info = clients
    fl = np.flatnonzero(x[:, 2] > x[:, 3])
    ri = np.flatnonzero(x[:, 2] < x[:, 3])
    data = []
    for cand, events, values, time, ref in [
        (fl, x[fl, 0], last, finish, i),
        (ri, x[ri, 0] + x[ri, 1] / 1000, first, join, i + 1),
    ]:
        order = np.argsort(values)
        ei, ci = near(events, values[order], w)
        mapping = np.full(len(x), -1)
        mapping[cand[ei]] = order[ci]
        ids = mapping[ref]
        ok = ids >= 0
        a = np.full((len(i), info.shape[1] + 1), np.nan)
        a[ok] = np.column_stack((info[ids[ok]], (values[ids[ok]] - time[ok]) * 1000))
        data.append(a)
    return np.column_stack([finish, track, *data])


def describe(arr):
    """Medians by prompt size for the temporally paired client events."""
    edges = [0, 32768, 131072, 262144, np.inf]
    for side, phase in [(-8, "fall"), (-4, "rise")]:
        for low, high in zip(edges, edges[1:]):
            mask = (arr[:, side] >= low) & (arr[:, side] < high)
            if mask.any():
                delay = arr[mask, side + 3]
                work = arr[mask, 1 + FIELDS.index(phase + "_commit_to_copy")]
                print(
                    phase,
                    low,
                    int(mask.sum()),
                    "client ms",
                    round(float(np.median(delay)), 4),
                    "commit to copy ms",
                    round(float(np.median(work)), 4),
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cycles", type=Path)
    p.add_argument("logs", type=Path)
    p.add_argument("clients", type=Path)
    p.add_argument("name")
    a = p.parse_args()
    f = a.clients / (a.name + ".jsonl")
    req, skipped = extract(f)
    assert not skipped
    choices = routes(f, a.logs / a.name / "router.log")
    roles = route_index(a.logs / a.name)
    times = []
    for r in [0, 1]:
        rows = [
            v
            for v in req.values()
            if choices.get(v.start) and roles[choices[v.start]["decision"]] == r
        ]
        base = min(v.start for v in rows) // 86400 * 86400
        assert max(v.end for v in rows) < base + 86400
        times.append(
            (
                np.array([v.end - base for v in rows]),
                np.array([v.start + v.ttft - base for v in rows]),
                np.array([(v.prompt, v.output, v.rate) for v in rows]),
            )
        )
    with np.load(a.name + ".host90.npz") as f:
        host = dict(f)
    for ms in (50, 80, 120, 180):
        arr = np.vstack(
            [
                joined(a.name, k, a.cycles, host, t, ms / 1000)
                for k, t in zip(("decode", "decode2"), times, strict=True)
            ]
        )
        if len(arr) != (host["depth"] >= 1).sum():
            raise ValueError("ambiguous or unmatched worker")
        describe(arr)
        np.save(a.name + f".near{ms}.npy", arr)
        print(
            ms,
            len(arr),
            [
                (
                    np.isfinite(arr[:, i]).sum().item(),
                    np.nanpercentile(arr[:, i], [5, 50, 95]).round(2).tolist(),
                )
                for i in (-5, -1)
            ],
        )


if __name__ == "__main__":
    main()
