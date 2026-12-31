"""Consecutive full -> partial -> full transitions and motion of the host queue.

Requires cycle_service86 --save, queue_snapshots87 and the same raw arrays.
The gap is from the latest target end to the latest next draft start, plus
the gap from its end to the next target. This is a critical-path envelope,
not a hardware utilization counter. A full-size no-change reference is an
optimistic sensitivity. It does not model seed and retirement work.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from pjrt_submission29 import normalized


def timestamps(stub, x):
    tr, d, fd, _, t, ft, _, ok = normalized(stub)
    i = np.flatnonzero(ok[1:] & ok[:-1])
    j = i + 1
    a = tr[i, :, 2].max(1)
    b = tr[i, :, 3].max(1)
    c = tr[j, :, 0].max(1)
    e = tr[j, :, 1].max(1)
    g = tr[j, :, 2].max(1)
    assert np.array_equal(x[:, 0], a / 1e6)
    assert np.array_equal(x[:, 1], (g - a) / 1e3)
    assert np.array_equal(x[:, 4], (b - a) / 1e3)
    assert np.array_equal(x[:, 5], (e - c) / 1e3)
    # Latest-rank host starts and return from the PJRT scheduling call.
    return dict(
        first=(c - b) / 1e3,
        second=(g - e) / 1e3,
        tbegin=(t[j].max(1) - b) / 1e3,
        tend=(ft[j].max(1) - b) / 1e3,
        dbegin=(d[j].max(1) - b) / 1e3,
        dend=(fd[j].max(1) - b) / 1e3,
        late=(fd[j].max(1) > b).astype(float),
    )


def turns(x, cap, cutoff):
    ts, dt, r, s, _, _ = x.T
    if not (
        np.all(np.diff(ts) > 0)
        and np.all(dt > 0)
        and cap > 1
        and cutoff > 0
        and np.all((r > 0) & (r <= cap) & (s > 0) & (s <= cap))
    ):
        raise ValueError("invalid cycles")
    link = (s[:-1] == r[1:]) & (np.diff(np.rint(ts * 1e6)) == np.rint(dt[:-1] * 1e3))
    fall = (r == cap) & (s < cap)
    up = (r < cap) & (s == cap)
    pair = fall[:-1] & link & up[1:]
    brief = pair & (s[:-1] == cap - 1) & (dt[:-1] < cutoff) & (dt[1:] < cutoff)
    return fall, pair, np.flatnonzero(brief), link


def around(q, start, stop, window):
    if not len(q) or not np.all(np.diff(q[:, 0]) >= 0) or np.any(stop <= start):
        raise ValueError("invalid snapshots/window")
    # Use the native microsecond clock even for the derived end boundary.
    stamp = np.rint(q[:, 0] * 1e6)
    start, stop, window = (np.rint(x * 1e6) for x in (start, stop, window))
    before = np.searchsorted(stamp, start, "left") - 1
    after = np.searchsorted(stamp, stop, "right")
    inside = (before >= 0) & (after < len(q))
    before = np.clip(before, 0, len(q) - 1)
    after = np.clip(after, 0, len(q) - 1)
    known = inside & (start - stamp[before] <= window) & (stamp[after] - stop <= window)
    depth = np.minimum(q[before, 3], q[after, 3])
    return known, depth


def counts(x, q, cap, extra, cutoff=100, window=0.75):
    ts, dt, r, s, main, draft = x.T
    full = (r == cap) & (s == cap) & (dt < cutoff)
    fall, pair, i, link = turns(x, cap, cutoff)
    j = i + 1
    if not full.any():
        raise ValueError("no full cycles")
    known, depth = around(q, ts[i], ts[j] + dt[j] / 1000, window)
    main_ref = dt[full].mean()
    good = known & (depth > 0)
    adjacent = (i > 0) & (j + 1 < len(x))
    left = np.maximum(i - 1, 0)
    right = np.minimum(j + 1, len(x) - 1)
    local = (
        adjacent
        & full[left]
        & full[right]
        & link[left]
        & link[np.minimum(j, len(link) - 1)]
    )
    control = dt[left] + dt[right]
    dtpair = dt[i] + dt[j]
    ref_rate = cap / main_ref
    # Rows of the first cycle are full and those of the next are cap-1.
    # Give credit only once for the recovered slot.
    recover = ref_rate * dtpair - (2 * cap - 1)
    agg = Counter(
        dict(
            cycles=len(x),
            rows=int(r.sum()),
            ms=float(dt.sum()),
            falls=int(fall.sum()),
            one=int(pair.sum()),
            brief=len(i),
            known=int(known.sum()),
            ready=int(good.sum()),
            two=int((known & (depth >= 2)).sum()),
            deep=int((known & (depth >= 4)).sum()),
            recovered=float(recover.sum()),
            ready_recovered=float(recover[good].sum()),
            adj=int(local.sum()),
            adj_ready=int((local & good).sum()),
            adj_ms=float(dtpair[local].sum()),
            adj_ref=float(control[local].sum()),
            adj_fullmean=main_ref * int(local.sum()) * 2,
            missing_links=int((~link).sum()),
        )
    )
    for k, sub in [("full", full), ("down", i), ("up", j)]:
        values = dict(wall=dt, main=main, draft=draft, gap=dt - main - draft, **extra)
        agg[k + "_n"] = len(dt[sub])
        for key, a in values.items():
            agg[k + "_" + key] = float(a[sub].sum())
    return agg


def summary(c):
    out = {
        k: c[k]
        for k in (
            "cycles",
            "rows",
            "falls",
            "one",
            "brief",
            "known",
            "ready",
            "two",
            "deep",
            "adj",
            "adj_ready",
            "missing_links",
        )
    }
    out["row_pct"] = 100 * c["brief"] / c["rows"]
    out["both_pct"] = 100 * c["ready"] / max(c["known"], 1)
    out["ideal_pct"] = 100 * c["recovered"] / c["rows"]
    out["ideal_both_pct"] = 100 * c["ready_recovered"] / c["rows"]
    out["adj_ms"] = c["adj_ms"] / max(c["adj"], 1)
    out["ref_ms"] = c["adj_ref"] / max(c["adj"], 1)
    for k in ["full", "down", "up"]:
        out[k] = {
            key[len(k) + 1 :]: round(value / c[k + "_n"], 5)
            for key, value in c.items()
            if key.startswith(k + "_") and key != k + "_n" and c[k + "_n"]
        }
    return {k: round(v, 5) if isinstance(v, float) else v for k, v in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prefix")
    p.add_argument("cap", type=int)
    a = p.parse_args()
    files = sorted(Path(".").glob(a.prefix + ".decode*.cycle86.npy"))
    if len(files) < 1:
        raise RuntimeError("missing cycle arrays")
    agg = {
        (c, w): Counter()
        for c, w in [(100, 0.75), (50, 0.75), (250, 0.75), (100, 0.5), (100, 1.0)]
    }
    for path in files:
        stub = path.name.split(".cycle86")[0]
        x = np.load(path)
        q = np.load(stub + ".queue87.npy")
        extra = timestamps(stub, x)
        assert np.allclose(
            extra["first"] + extra["second"], x[:, 1] - x[:, 4] - x[:, 5]
        )
        for (c, w), out in agg.items():
            out.update(counts(x, q, a.cap, extra, c, w))
    for (c, w), out in agg.items():
        print(json.dumps(dict(cutoff=c, window=w, **summary(out))), flush=True)


if __name__ == "__main__":
    main()
