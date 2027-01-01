"""Prepare private per-request generation work using observed cycles.

Clocks are relative seconds. Keep all original client epochs out of outputs.
A work unit is an equivalent median stable decode cycle. It is not a token.
"""

import json
from bisect import bisect_right
from pathlib import Path

import numpy as np


def fit(a, width=131072, cutoff=32):
    """Median milliseconds per batch and prompt-length band."""
    assert width > 0 and cutoff > 0 and np.min(a[:, 2]) == 1
    profiles = {}
    for n in range(1, int(np.max(a[:, 2])) + 1):
        part = a[a[:, 2] == n]
        idx = part[:, 3].astype(np.int64) // width
        knots = []
        for k in np.unique(idx):
            b = part[idx == k]
            if len(b) >= cutoff:
                knots.append((b[:, 3].mean(), np.median(b[:, 4]) / 1000, len(b)))
        assert len(knots) >= 2
        x, t, counts = np.array(knots).T
        assert np.all(np.diff(x) > 0) and np.all(t > 0)
        profiles[n] = (x.tolist(), t.tolist(), counts.astype(int).tolist())
    return profiles


def service(p, n, tokens):
    xs, ts, _ = p[n]
    j = bisect_right(xs, tokens)
    if j == 0:
        return ts[0], True
    if j == len(xs):
        return ts[-1], tokens > xs[-1]
    h = (tokens - xs[j - 1]) / (xs[j] - xs[j - 1])
    return ts[j - 1] + (ts[j] - ts[j - 1]) * h, False


def work(f, e, lengths, profiles):
    """Integrate dt/T over [first, end) for each request on a single D."""
    assert np.all(e >= f) and np.all(lengths >= 0)
    edges, idx = np.unique(np.r_[f, e], return_inverse=True)
    a, b = idx.reshape((2, len(f)))
    sign = np.r_[np.ones(len(f), dtype=np.int64), -np.ones(len(f), dtype=np.int64)]
    n = np.bincount(idx, weights=sign).cumsum()[:-1].astype(int)
    tokens = np.bincount(idx, weights=sign * np.tile(lengths, 2)).cumsum()[:-1]
    dt = np.diff(edges)
    assert n.min() >= 0 and n.max() <= max(profiles)
    inc = np.zeros(len(n))
    clip = np.zeros(len(n), dtype=bool)
    for k in np.unique(n):
        if k == 0:
            continue
        xs, ts, _ = profiles[int(k)]
        keep = n == k
        inc[keep] = dt[keep] / np.interp(tokens[keep], xs, ts)
        clip[keep] = (tokens[keep] < xs[0]) | (tokens[keep] > xs[-1])
    v = np.r_[0, inc.cumsum()]
    w = v[b] - v[a]
    assert np.all((w > 0) == (e > f))
    np.testing.assert_allclose(w.sum(), inc @ n, atol=1e-6, rtol=1e-10)
    return w, float(dt[clip].sum()), float(dt[n > 0].sum()), int(n.max())


def load(clients, cycles, name, width=131072, cutoff=32):
    y = np.load(Path(clients) / (name + ".clients.npy"))
    raw = np.load(Path(cycles) / (name + ".stable.npy"), mmap_mode="r")
    p = fit(raw, width, cutoff)
    assert y.shape[1] == 15 and set(y[:, 0]) == {0, 1}
    assert np.all(np.diff(y[:, 1]) >= 0)
    x = y.copy()
    x[:, 1:5] -= y[:, 1].min()
    x[:, 10] = np.where(y[:, 11] == 1, y[:, 10] - y[:, 1].min(), -1.0)
    # Client resolution can hide a very short span, even for two chunks.
    tiny = x[:, 4] - x[:, 3] <= 1e-6
    assert np.all(x[tiny, 8] <= 0) and np.all(x[tiny, 9] <= 2)
    assert np.all(x[tiny, 4] - x[tiny, 3] >= -1e-6)
    x[tiny, 4] = x[tiny, 3]
    w = np.zeros(len(y))
    clip = busy = 0
    for i in (0, 1):
        s = x[:, 0] == i
        w[s], c, t, m = work(x[s, 3], x[s, 4], x[s, 5], p)
        assert m == max(p)
        clip += c
        busy += t
    return x, w, p, clip / busy


def mapping(clients, pair, folder, n):
    """Match timed rows by finish, prompt and output, then verify the clocks."""
    y = np.load(Path(clients) / (n + ".clients.npy"))
    d = json.loads((Path(pair) / (n + ".both")).read_bytes())
    r = np.array([q[:5] for q in d["rows"]])
    side, route = np.array(d["routes"])[:, :2].T

    def index(e, p, out):
        return int(round(e)), int(p), int(out)

    lookup = {index(v[4] * 1e6, v[5], v[6]): j for j, v in enumerate(y)}
    assert len(lookup) == len(y) == len(r)
    order = np.array([lookup[index(*v[2:5])] for v in r])
    assert np.array_equal(np.sort(order), np.arange(len(y)))
    np.testing.assert_array_equal(side, y[order, 0])
    np.testing.assert_allclose(r[:, 1:3], y[order, 3:5] * 1e6, atol=1.0, rtol=0)
    np.testing.assert_allclose(route, y[order, 2] * 1e6, atol=1.0, rtol=0)

    def read(mode):
        q = np.load(Path(folder) / (n + "." + mode + ".picks.npy"))
        assert q.shape == (len(y), 2)
        z = np.empty(len(y), dtype=int)
        z[order] = q[:, 0].astype(int)
        assert set(z) <= {0, 1}
        return z

    np.testing.assert_array_equal(read("ref"), y[:, 0])
    return read
