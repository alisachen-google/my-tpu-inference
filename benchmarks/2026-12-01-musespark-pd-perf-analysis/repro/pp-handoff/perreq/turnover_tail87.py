"""Client sensitivity to time outside target and draft on short drop/refill pairs.

All client samples with a speed remain in the score. Use only a local clock
match and a queue snapshot on both sides. Keep the measured mean gap of a
regular full step, allowing removal of its excess from larger gaps only.
This is a fixed-interval sensitivity, not an execution or scheduling model.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from phase_tail30 import cumulative, route_index
from stream_visibility68 import p90
from target_mix import extract
from turn_eviction import routes

from turnover87 import around, turns


def gaps(x, q, tr, cap):
    ts, dt, r, s, main, draft = x.T
    full = (r == cap) & (s == cap) & (dt < 100)
    ref = (dt - main - draft)[full].mean()
    if ref < 0:
        raise ValueError("invalid gap estimate")
    _, _, i, _ = turns(x, cap, 100)
    j = i + 1
    known, depth = around(q, ts[i], ts[j] + dt[j] / 1000, 0.75)
    use = known & (depth >= 1)
    k = np.sort(np.r_[i[use], j[use]])
    # Re-align with the original launches rather than relying on dense
    # indexing when a rank has a missing PJRT entry.
    idx = np.flatnonzero(tr[:, :, 2].min(1) > 0)
    target = tr[idx, :, 2].max(1)
    u = idx[np.searchsorted(target, np.rint(ts[k] * 1e6))]
    v = u + 1
    b = tr[u, :, 3].max(1)
    c = tr[v, :, 0].max(1)
    d = tr[v, :, 1].max(1)
    e = tr[v, :, 2].max(1)
    assert np.array_equal(np.rint(ts[k] * 1e6), tr[u, :, 2].max(1))
    assert np.array_equal(np.rint((ts[k] + dt[k] / 1e3) * 1e6), e)
    assert np.all((c >= b) & (e >= d) & (d >= c))
    left = np.column_stack((b, d))
    right = np.column_stack((c, e))
    extra = (right - left).sum(1)
    rate = 1 - np.minimum(1, ref * 1000 / np.maximum(1, extra))
    return (right - rate[:, None] * (right - left)).ravel(), right.ravel(), len(k) // 2


def apply(intervals, records):
    if not np.all(np.isfinite(records)):
        raise ValueError("bad clock")
    starts, ends, rates = records.T
    if np.any((rates <= 0) | (ends <= starts)):
        raise ValueError("bad stream")
    left, right = intervals
    shares = np.diff(cumulative(left, right, np.stack((starts, ends))), axis=0)[0] / (
        ends - starts
    )
    if np.any((shares < -1e-8) | (shares >= 1)):
        raise ValueError("invalid overlap")
    return np.maximum(0, shares)


def projected(rates, shares):
    return [round(p90(rates / (1 - f * shares)), 4) for f in (0, 0.25, 0.5, 1.0)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("n")
    p.add_argument("cap", type=int)
    p.add_argument("events", type=Path)
    p.add_argument("cached", type=Path)
    a = p.parse_args()
    prof = Path("perreq") / (a.n + ".jsonl")
    rows, omit = extract(prof)
    assert not omit
    table = [q for q in rows.values() if q.rate > 0]
    midnight = min(q.start for q in table) // 86400 * 86400
    assert max(q.end for q in table) < midnight + 86400
    rates = np.array([q.rate for q in table])
    check = json.loads(Path("stall", a.n + ".digest.json").read_text())
    assert check["output_error"] == 0 and abs(check["p90"] - p90(rates)) < 0.011
    choices = routes(prof, a.events / a.n / "router.log")
    names = route_index(a.events / a.n)
    shares = np.zeros(len(table))
    matched = np.zeros(len(table), bool)
    touched = Counter()
    for role in sorted(names.values()):
        stem = str(a.cached / (a.n + ".decode" + (str(role + 1) if role else "")))
        x = np.load(stem + ".cycle86.npy")
        q = np.load(stem + ".queue87.npy")
        tr = np.load(stem + ".rank29.npy", mmap_mode="r")
        left, right, count = gaps(x, q, tr, a.cap)
        touched["pairs"] += count
        touched["gap_seconds"] += round(float(np.sum(right - left)) / 1e6, 4)
        items = []
        indices = []
        for i, t in enumerate(table):
            if t.start not in choices or names[choices[t.start]["decision"]] != role:
                continue
            seconds = (t.output - 1) / t.rate
            # Keep spans at or below the cross-clock tolerance unchanged.
            if seconds <= 0.01 or abs(seconds - t.generation) > 0.01:
                continue
            start = t.start + t.ttft - midnight
            items.append([start * 1e6, (start + seconds) * 1e6, t.rate])
            indices.append(i)
        assert indices and not matched[indices].any()
        matched[indices] = True
        shares[indices] = apply((left, right), np.array(items))
    slow = rates < p90(rates)
    print(
        json.dumps(
            dict(
                timed=len(table),
                unmapped=int((~matched).sum()),
                exposed=int((shares > 1e-8).sum()),
                slow=int(slow.sum()),
                slow_exposed=int((slow & (shares > 1e-8)).sum()),
                p90=projected(rates, shares),
                **touched,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
