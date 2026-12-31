"""Paired neighboring decode turns in a common time window, PP vs SP+EP.

Input names must refer to the same serving geometry and load. Use the
cycle_service86 and queue_snapshots87 extracts. The latest-rank envelope
partitions elapsed time, not hardware activity. The difference of local
contrasts compares drop/refill pairs after removing their two neighbors.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from matched_runs30 import summary
from phase_tail30 import boundary
from stream_visibility68 import p90
from target_mix import extract
from turnover87 import around, turns

PHASES = "main before_d schedule_d after_d draft before_t schedule_t after_t".split()
KEYS = PHASES + [
    "wall",
    "fall",
    "rise",
    "prior_rows",
    "prior_transfers",
    "prior_ready",
    "next_ready",
]


def stream(stub):
    x = np.load(stub + ".cycle86.npy")
    q = np.load(stub + ".queue87.npy")
    tr = boundary(stub, 1e9)
    if not (
        np.array_equal(tr[:, 0] / 1e6, x[:, 0])
        and np.array_equal((tr[:, -1] - tr[:, 0]) / 1000, x[:, 1])
    ):
        raise ValueError("cycle boundaries do not align")
    return x, q, np.diff(tr, axis=1) / 1e3


def events(x, q, cuts, cap, lo, hi, window=0.75):
    ts, dt, r, s, main, draft = x.T
    if not (
        np.allclose(cuts.sum(1), dt)
        and np.allclose(cuts[:, 0], main)
        and np.allclose(cuts[:, 4], draft)
    ):
        raise ValueError("inconsistent duration")
    full = (r == cap) & (s == cap) & (dt < 100)
    _, _, i, link = turns(x, cap, 100)
    # Only isolated one-row dips with an adjacent full step on each side.
    i = i[(i > 0) & (i + 2 < len(x))]
    i = i[full[i - 1] & full[i + 2] & link[i - 1] & link[i + 1]]
    end = ts + dt / 1e3
    i = i[(ts[i - 1] >= lo) & (end[i + 2] <= hi)]
    known, depth = around(q, ts[i], end[i + 1], window)
    i, depth = i[known], depth[known]
    stamp = np.rint(q[:, 0] * 1e6)
    left = q[np.searchsorted(stamp, np.rint(ts[i] * 1e6), "left") - 1]
    right = q[np.searchsorted(stamp, np.rint(end[i + 1] * 1e6), "right")]
    assert np.array_equal(depth, np.minimum(left[:, 3], right[:, 3]))
    fall = cuts[i] - cuts[i - 1]
    rise = cuts[i + 1] - cuts[i + 2]
    local = fall + rise
    extra = np.column_stack(
        (local, local.sum(1), fall.sum(1), rise.sum(1), left[:, 1:], right[:, 3])
    )
    assert extra.shape[1] == len(KEYS)
    return ts[i], depth, extra


def capacity(x, q, cap, lo, hi):
    ts, dt, r, s, main, draft = x.T
    use = (ts >= lo) & (ts + dt / 1e3 <= hi)
    q = q[(q[:, 0] >= lo) & (q[:, 0] < hi)]
    t = Counter(
        cycles=int(use.sum()),
        rows=int(r[use].sum()),
        ms=float(dt[use].sum()),
        target=float(main[use].sum()),
        draft=float(draft[use].sum()),
        gap=float((dt[use] - main[use] - draft[use]).sum()),
        samples=len(q),
        ready=int((q[:, 3] > 0).sum()),
        empty=int((q[:, 3] == 0).sum()),
        pressure=int(((q[:, 1] < cap) & (q[:, 3] == 0)).sum()),
        partial=int((q[:, 1] < cap).sum()),
        requested=int(q[:, 3].sum()),
    )
    for k, take in [
        ("full", (r == cap) & (s == cap) & (dt < 100)),
        ("partial", (r < cap) & (s == r) & (dt < 100)),
        ("change", (r != s) & (dt < 100)),
        ("long", dt >= 100),
    ]:
        take = take & use
        t.update(
            {
                k + "_m": float(dt[take].sum()),
                k + "_r": float(r[take].sum()),
                k + "_n": int(take.sum()),
            }
        )
    assert (
        sum(t[k + "_n"] for k in ("full", "partial", "change", "long")) == t["cycles"]
    )
    return t


def service(data, client, lo, hi, chips):
    c = Counter()
    for d in data:
        c.update(d)
    step = c["ms"] / c["cycles"]
    out = client[4] * chips
    elapsed = hi - lo
    rps = c["rows"] / elapsed
    result = dict(
        tpc=client[3],
        output=client[4],
        p90=client[6],
        completions=int(client[1]),
        occupancy=client[8],
        ttft=client[5],
        ms=step,
        cover=c["ms"] / (len(data) * elapsed * 1000),
        rows=c["rows"] / c["cycles"],
        rows_s=rps,
        out_per_row=out / rps,
        mix=client[3] / client[4],
        queue=c["requested"] / c["samples"],
        empty_pct=100 * c["empty"] / c["samples"],
        short_idle_pct=100 * c["pressure"] / c["samples"],
        prior_empty_if_under_pct=100 * c["pressure"] / max(1, c["partial"]),
        main_ms=c["target"] / c["cycles"],
        draft_ms=c["draft"] / c["cycles"],
        gap_ms=c["gap"] / c["cycles"],
    )
    for k in ("full", "partial", "change", "long"):
        result[k + "_time"] = 100 * c[k + "_m"] / c["ms"]
        result[k + "_step"] = c[k + "_m"] / max(1, c[k + "_n"])
    assert np.isclose(
        result["rows"]
        * 1000
        / step
        * result["cover"]
        * len(data)
        * result["out_per_row"]
        * result["mix"]
        / chips,
        client[3],
    )
    return result


def aggregate(parts):
    return tuple(np.concatenate(a) for a in zip(*parts, strict=True))


def condense(row):
    return {k: round(float(v), 5) for k, v in row.items()}


def compare(arms, lo, hi, min_ready=0, seconds=120, draws=4000, seed=89, *, keys=KEYS):
    blocks = int((hi - lo) / seconds)
    if blocks < 5:
        raise ValueError("too few common time blocks")
    edges = np.linspace(lo, hi, blocks + 1)

    def cells(item):
        times, depth, rows = item
        keep = depth >= min_ready
        idx = np.searchsorted(edges, times[keep], "right") - 1
        if len(idx) == 0 or idx.min() < 0 or idx.max() >= blocks:
            raise ValueError("event out of bounds or empty")
        sums = np.zeros((blocks, rows.shape[1]))
        np.add.at(sums, idx, rows[keep])
        n = np.bincount(idx, minlength=blocks)
        return n, sums / np.maximum(1, n[:, None])

    (np_, p), (ns, s) = map(cells, arms)
    weights = np.minimum(np_, ns)
    valid = weights > 0
    if int(valid.sum()) < 5:
        raise ValueError("sparse paired blocks")
    # Weight only time cells with both arms present. One block is one
    # sampling unit, even if neighboring turns share a control step.
    rng = np.random.default_rng(seed)
    weights = weights[valid]
    p = p[valid]
    s = s[valid]
    n = len(weights)
    copies = rng.multinomial(n, np.ones(n) / n, size=draws) * weights
    draws = copies @ (p - s) / copies.sum(1, keepdims=True)
    p0 = np.average(p, axis=0, weights=weights)
    s0 = np.average(s, axis=0, weights=weights)

    def record(v):
        return condense(dict(zip(keys, v, strict=True)))

    return dict(
        blocks=n,
        pp_n=int(np_.sum()),
        sp_n=int(ns.sum()),
        paired_weight=int(weights.sum()),
        pp=record(p0),
        sp=record(s0),
        diff=record(p0 - s0),
        low=record(np.percentile(draws, 2.5, axis=0)),
        high=record(np.percentile(draws, 97.5, axis=0)),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("pp")
    p.add_argument("sp")
    p.add_argument("cap", type=int)
    p.add_argument("--save", type=Path)
    p.add_argument(
        "--chips",
        type=int,
        default=12,
        help="combined effective chips in the two-decoder layout",
    )
    a = p.parse_args()
    families = [a.pp, a.sp]
    turns_by_arm = []
    for n in families:
        rows, skip = extract(Path("perreq", n + ".jsonl"))
        assert not skip
        turns_by_arm.append(list(rows.values()))
    left = max(min(t.start for t in rows) for rows in turns_by_arm)
    right = min(max(t.end for t in rows) for rows in turns_by_arm)
    midnight = left // 86400 * 86400
    assert midnight <= left < right <= midnight + 86400
    lo, hi = left - midnight, right - midnight
    rv = dict(seconds=hi - lo, names=families)
    evs = []
    for n, rows in zip(families, turns_by_arm, strict=True):
        ev = []
        members = []
        for r in ("decode", "decode2"):
            stem = str(a.cache / (n + "." + r))
            x, q, cuts = stream(stem)
            ev.append(events(x, q, cuts, a.cap, lo, hi))
            members.append(capacity(x, q, a.cap, lo, hi))
            if a.save:
                np.save(a.save / (n + "." + r + ".phase89.npy"), cuts)
        client = summary(rows, left, right, len(members), a.chips)
        client[6] = p90(
            np.asarray([row.rate for row in rows if left < row.end <= right])
        )
        rv[n] = condense(service(members, client, lo, hi, a.chips))
        evs.append(aggregate(ev))
    for level in [0, 1, 4]:
        rv[str(level)] = compare(evs, lo, hi, level)
    for secs in [60, 240]:
        rv["seconds" + str(secs)] = compare(evs, lo, hi, 1, secs)
    if a.save:
        for n, es in zip(families, evs, strict=True):
            np.savez(a.save / (n + ".event89.npz"), t=es[0], depth=es[1], phase=es[2])
    print(json.dumps(rv), flush=True)


if __name__ == "__main__":
    main()
