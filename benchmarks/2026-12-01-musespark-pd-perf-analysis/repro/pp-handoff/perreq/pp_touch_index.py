"""Private PP0 admission and ready intervals for a prefix-touch sensitivity.
Use strict PP links only when constructing waiting sets. Unmatched requests
still exercise the cache but cannot cause synthetic waiting-prefix touches.
"""

import json
from collections import defaultdict

import numpy as np


def trace(stages, mass, clients, n):
    y = np.load(clients / (n + ".clients.npy"))
    v = np.load(stages / (n + ".stages.npz"))["v"]
    d = np.load(stages / "strict" / (n + ".ext.npz"))
    valid = np.load(mass / (n + ".edge.mass.npz"))["valid"]
    day = int(y[:, 1].min() // 86400) * 86400
    at = v[:, 0, 0] + day
    assert np.all(np.diff(at) >= 0)
    bins = defaultdict(list)
    for i, row in enumerate(y):
        if row[11] == 1:
            bins[int(row[0]), int(row[12]), int(row[13])].append(i)
    assert sum(map(len, bins.values())) == int(valid.sum())
    # A record holds route, D offer, bootstrap and admission times plus
    # the first batch. Original clocks are retained until after the join.
    steps = np.full((len(y), 5), np.nan)
    for x, a in zip(d["x"][valid], d["ages"][valid], strict=True):
        ids = bins[int(x[0]), int(a[0]), int(a[1])]
        q = [
            j
            for j in ids
            if abs(y[j, 3] - x[5]) < 1.0e-4 and abs(y[j, 2] - x[1]) < 0.0011
        ]
        assert len(q) == 1
        j = q[0]
        assert np.isnan(steps[j, 0]) and abs(at[int(a[0])] - a[2]) < 1.0e-5
        steps[j] = [x[1], x[2], x[3], a[2], a[0]]
    ok = y[:, 11] == 1
    assert np.all(np.isnan(steps[~ok]))
    assert np.all(np.diff(steps[ok, :4], axis=1) >= -1.0e-5)
    assert np.all(np.diff(y[:, 1]) >= 0)
    return y, at, steps


def verify(source, y):
    profile = []
    for line in source.open():
        v = json.loads(line)
        meta = v["metadata"]
        p = int(
            (((v.get("metrics") or {}).get("input_sequence_length") or {}).get("value"))
            or 0
        )
        if (
            p > 256
            and not meta.get("was_cancelled")
            and meta["benchmark_phase"] == "profiling"
        ):
            profile.append((meta["request_start_ns"] / 1e9, p))
    assert len(set(profile)) == len(profile)
    np.testing.assert_array_equal(np.array(sorted(profile)), y[:, [1, 5]])


def arrange(data, y, at, steps, queue, handicap=4096):
    """The cache observes each complete prompt once, at its first PP step."""
    assert queue in ("ready", "offer", "route")
    keep = [r for r in data if r[1]]
    warm = [r for r in data if not r[1]]
    assert len(keep) == len(y)
    for row, (ids, _, cached) in zip(y, keep, strict=True):
        assert len(ids) == int((row[5] - 1) // 256)
        assert cached == row[5] - row[7]
    verified = np.isfinite(steps[:, 4])
    guess = np.searchsorted(at, 0.5 * (y[:, 2] + y[:, 3]))
    clk = np.where(verified, steps[:, 4], guess).astype(int)
    assert np.min(clk) >= 0 and np.max(clk) <= len(at)
    # Route order approximates PP intake. LPF shifts the score against newer
    # requests. Do not pass synthetic page-array lengths into this calculation.
    rank = np.argsort(np.argsort(y[:, 2], kind="stable"), kind="stable")
    priority = handicap * rank - y[:, 5]
    order = np.lexsort((rank, priority, clk))
    result = warm + [keep[j] for j in order]
    inverse = np.empty(len(keep), dtype=int)
    inverse[order] = np.arange(len(warm), len(result))
    waiting = defaultdict(list)
    bootstrap = defaultdict(list)
    # Sampling the scheduler at batch starts is approximate. Bound the
    # unknown bootstrap exposure by moving its start clock or omitting it.
    begin = {"ready": 2, "offer": 1, "route": 0}[queue]
    for j in np.flatnonzero(verified):
        live, finish = steps[j, 2], clk[j]
        start = np.searchsorted(at, steps[j, begin] - 1.0e-6)
        ready = min(finish, np.searchsorted(at, live - 1.0e-6))
        start = min(ready, start)
        for i in range(start, ready):
            bootstrap[i].append(j)
        for i in range(ready, finish + 1):
            waiting[i].append(j)
    sets = defaultdict(list)
    for i in sorted(set(waiting) | set(bootstrap)):
        enrolled = np.searchsorted(clk[order], i)
        assert enrolled < len(keep)
        idx = len(warm) + enrolled
        w = sorted(waiting[i], key=lambda j: (priority[j], rank[j]))
        b = sorted(bootstrap[i], key=lambda j: rank[j])
        assert all(inverse[j] >= idx for j in w + b)
        sets[idx].append((w, b))
    return result, keep, sets
