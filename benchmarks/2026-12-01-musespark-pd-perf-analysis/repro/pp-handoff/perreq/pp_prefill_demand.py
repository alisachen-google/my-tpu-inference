"""Locate unfilled decode positions relative to a prefill request's first checkpoint.

Attribute row-time using strictly previous TP0 queue snapshots. Bracket
the in-progress interval with independent scheduler logs when present.
This is a retrospective exposure measurement. Boots may be waiting on
storage or already in service and a first checkpoint does not imply that
all chunks have been sent. Only observations from the profiled client
interval are eligible. Two disaggregated decode workers are required.
"""

from pathlib import Path
import argparse
import json
import numpy as np


def cover(starts, ends, at):
    if len(starts) != len(ends) or np.any(starts > ends):
        raise ValueError("inverted interval")
    return np.searchsorted(np.sort(starts), at, side="right") - np.searchsorted(
        np.sort(ends), at, side="right"
    )


def queue(q, t, age):
    if (
        q.ndim != 2
        or q.shape[1] != 6
        or len(q) < 2
        or not np.isfinite(q).all()
        or np.any(q < 0)
        or np.any(np.diff(q[:, 0]) < 0)
    ):
        raise ValueError("need ordered, nonnegative D gauges")
    idx = np.searchsorted(q[:, 0], t, side="left") - 1
    valid = (idx >= 0) & (t - q[idx, 0] <= age)
    return valid, q[idx, 1:5].T


def prepare(n, clocks, routes, scratch, first):
    from pp_admission_stages import side, match
    from phase_tail30 import route_index
    from pp_route_bracket import bounded_routes
    from pp_route_pressure import gauges

    assigned = bounded_routes(
        Path("perreq", n + ".jsonl"), routes / n / "router.log", include_time=True
    )
    lookup = route_index(routes / n)
    g, _ = gauges(clocks / (n + ".qq"))
    out = []
    turns, obs, w, r = side(n, (clocks, routes, scratch, first))
    selected = match(w, r, 0.06)
    for k, (ph, v, dev, host, recall) in obs.items():
        t = turns[k]
        m = assigned[t.start]
        if m["decision"] not in lookup:
            raise ValueError("unknown D")
        dest = lookup[m["decision"]]
        route, offer, boot, check, ttft = t.start + np.cumsum(ph, dtype=float)
        if (
            abs(ttft - t.start - t.ttft) > 1e-4
            or abs(route - m["decision_ns"] / 1e9) > 1e-4
        ):
            raise ValueError("unmatched time")
        if k in selected:
            admit = boot + selected[k][0]
            if not boot <= admit <= check + 1e-5:
                raise ValueError("bad first issue")
            admit = min(admit, check)
        else:
            admit = boot
        out.append(
            [
                dest,
                route,
                offer,
                boot,
                check,
                ttft,
                admit,
                v.prompt,
                t.new,
                dev,
                host,
                v.received,
            ]
        )
    gauges_by_rank = []
    for i in (0, 1):
        a = np.asarray(g[i], dtype=float)
        a[:, 0] /= 1e6
        gauges_by_rank.append(a)
    print(
        n,
        "turns joined, strictly matched first",
        len(turns),
        len(out),
        len(selected),
        flush=True,
    )
    return np.array(out), gauges_by_rank


def analyze(x, g, cap, age, trim=0):
    if (
        len(g) != 2
        or min(cap, age) <= 0
        or trim < 0
        or not np.isfinite([cap, age, trim]).all()
    ):
        raise ValueError("bad policy")
    if (
        x.ndim != 2
        or x.shape[1] != 12
        or len(x) < 2
        or not np.isfinite(x).all()
        or np.any(x < 0)
        or not np.all(np.isin(x[:, 0], [0, 1]))
        or np.any(np.diff(x[:, 1:6], axis=1) < 0)
        or np.any(x[:, 6] < x[:, 3])
        or np.any(x[:, 6] > x[:, 4])
    ):
        raise ValueError("bad stage clocks")
    start = x[:, 1].min() + trim
    stop = x[:, 5].max() - trim
    if stop <= start:
        raise ValueError("empty window")
    tt = np.unique(
        np.concatenate(
            (
                [start, stop],
                x[:, 1:7].ravel(),
                *(v[:, 0] for v in g),
                *(v[:, 0] + age for v in g),
            )
        )
    )
    tt = tt[(tt >= start) & (tt <= stop)]
    dur = np.diff(tt)
    t = tt[:-1] + dur / 2
    before = [queue(q, t, age) for q in g]
    known = before[0][0] & before[1][0]
    stamps = []
    for r in range(2):
        z = x[x[:, 0] == r]
        stamps.append(
            [
                cover(z[:, a], z[:, b], t)
                for a, b in ((1, 2), (2, 3), (3, 4), (4, 5), (3, 6))
            ]
        )
    out = {}

    def add(k, w):
        out[k] = out.get(k, 0.0) + float(np.sum(dur * w))

    for r in range(2):
        _, (run, pre, tr, ready) = before[r]
        _, (prun, _, _, pready) = before[1 - r]
        if np.any(known & ((run > cap) | (prun > cap))):
            raise ValueError("cap mismatch")
        to_offer, to_boot, pending, after, waiting = stamps[r]
        ppending = stamps[1 - r][2]
        pwait = stamps[1 - r][-1]
        vacancy = known * (cap - run)
        empty = vacancy * (ready == 0)
        with_xfer = empty * (tr > 0)
        busy_peer = (prun >= cap) | (pready > 0)
        add("possible", np.full(len(dur), cap))
        add("covered", known * cap)
        add("vacant", vacancy)
        add("no_ready", empty)
        add("with_xfer", with_xfer)
        add("peer_full", with_xfer * busy_peer)
        for label, v in [
            ("route_to_offer", to_offer),
            ("offer_to_boot", to_boot),
            ("boot_to_checkpoint", pending),
            ("checkpoint_to_first_token", after),
            ("known_large_wait", waiting),
        ]:
            add(label, with_xfer * (v > 0))
        add("only_after", with_xfer * (after > 0) * (pending == 0))
        add("only_before", with_xfer * (pending > 0) * (after == 0))
        add("neither", with_xfer * (pending == 0) * (after == 0))
        add("both", with_xfer * (pending > 0) * (after > 0))
        add("cross_opportunity", with_xfer * busy_peer * (pending > 0) * (ppending > 0))
        add("large_on_slow", with_xfer * busy_peer * (waiting > 0) * (ppending > 0))
        add("large_on_peer", with_xfer * busy_peer * (pending > 0) * (pwait > 0))
        add("large_both", with_xfer * busy_peer * (waiting > 0) * (pwait > 0))
        add("peer_ready", with_xfer * (pready > 0) * (pending > 0) * (ppending > 0))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("clocks", "routes", "scratch", "first"):
        p.add_argument(arg, type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--cap", type=int, default=4)
    p.add_argument("--private", type=Path)
    args = p.parse_args()
    for n in args.names:
        x, g = prepare(n, args.clocks, args.routes, args.scratch, args.first)
        if args.private:
            np.savez(args.private / (n + ".demand"), x=x, q0=g[0], q1=g[1])
        for age in (0.25, 0.5, 1.0):
            for trim in (0, 60):
                s = analyze(x, g, args.cap, age, trim)
                print(
                    "demand",
                    n,
                    age,
                    trim,
                    json.dumps({k: round(v, 5) for k, v in s.items()}),
                )
