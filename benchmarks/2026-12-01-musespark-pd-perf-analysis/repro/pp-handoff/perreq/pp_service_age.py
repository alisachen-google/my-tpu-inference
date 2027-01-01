"""Screen decode supply signals using historical admissions.

Only transmission reports visible at bootstrap, previous checkpoint events
and LPF rank are available to the selector. Future wall-clock observations
are labels, never inputs. A reordered request can still be blocked by
storage or co-launched. Stored trajectories already include the admitted
request, so scores are directional pressure, not end-to-end speedups.
"""

from collections import deque
from pathlib import Path
import argparse
import csv
import sys

import numpy as np
from pp_reports_replay import load, snapshot, proposals
from pp_admission_signal import opportunities, window
from pp_prefill_demand import queue


def pairs(x, gauges, cap, opts):
    age, margin, stages, penalty = opts.age, opts.margin, opts.stages, opts.penalty
    n = 2 * stages
    reports = snapshot(x, gauges, cap, age)
    table = opportunities(x, 60, margin)
    if not len(table):
        return []
    valid, choice = proposals(
        load(opts.source), x, table, reports, stages, penalty, margin
    )
    order = np.argsort(np.argsort(x[:, opts.arrival], kind="stable"), kind="stable")
    rank = order * penalty - x[:, 7]
    events = sorted((row[col], col, i) for i, row in enumerate(x) for col in (3, 4))
    cursor = 0
    starts = deque(maxlen=n)
    boots = deque(maxlen=n)
    ids = {tuple(row): i for i, row in enumerate(x)}
    count = [0, 0]
    obs = []
    for k in np.argsort(table[:, 6], kind="stable"):
        s = table[k, 6]
        h = ids[tuple(table[k])]
        d = int(x[h, 0])
        while cursor < len(events) and events[cursor][0] < s:
            t, c, i = events[cursor]
            p = int(x[i, 0])
            if c == 4:
                starts.append(p)
                count[p] += 1
            else:
                boots.append((p, i, count[p]))
            cursor += 1
        other = np.flatnonzero((x[:, 0] != d) & (x[:, 3] < s) & (x[:, 6] > s + margin))
        if len(other) == 0:
            assert not valid[k]
            continue
        j = other[rank[other].argmin()]
        gap = rank[j] - rank[h]
        if opts.arrival == 1:
            assert bool(0 <= gap <= 2 * n * penalty) == bool(valid[k])
        if not 0 <= gap <= 2 * n * penalty or len(boots) < n or len(starts) < n:
            continue
        last = {p: (i, v) for p, i, v in boots}
        delta = sum(p == d for p, _, _ in boots) - starts.count(d)
        history = delta < 0
        have = all(r in last and reports[last[r][0]] is not None for r in (0, 1))
        flip = {"history": history}
        if have:
            a, b = last[d][0], last[1 - d][0]
            hq, jq = reports[a], reports[b]
            dx = hq - jq
            cn = count[d] - last[d][1]
            co = count[1 - d] - last[1 - d][1]
            gap_s = cn - co
            last_s = int(starts[-1] == d) - int(starts[-1] != d)
            flip["report"] = dx > 0
            flip["history_tie"] = dx > 0 or (dx == 0 and history)
            flip["recent_tie"] = dx > 0 or (dx == 0 and last_s > 0)
            flip["since_tie"] = dx > 0 or (dx == 0 and gap_s > 0)
            flip["adjust"] = dx + gap_s > 0
            flip["partial"] = 2 * dx + gap_s > 0
            flip["once"] = dx + (cn > 0) - (co > 0) > 0
            flip["strict"] = dx > 0 and jq < 0
            for m in (stages // 2, stages, 2 * stages):
                m = max(1, m)
                lead = 2 * list(starts)[-m:].count(d) - m
                flip["service%d" % m] = dx > 0 or (dx == 0 and lead > 0)
                flip["debt%d" % m] = dx + lead > 0
        else:
            for kind in (
                "report",
                "history_tie",
                "recent_tie",
                "since_tie",
                "adjust",
                "partial",
                "once",
                "strict",
                *[
                    f"{f}{m}"
                    for f in ("service", "debt")
                    for m in (max(1, stages // 2), stages, 2 * stages)
                ],
            ):
                flip[kind] = history
        if opts.arrival == 1:
            assert flip["report"] == bool(choice[k])
        obs.append((h, j, have, flip))
    return obs


def label(q, t, cap, age, lookahead):
    ts = t + lookahead
    seen, y = window(q, ts.ravel(), cap, age)
    (av0, (r0, _, tr0, w0)), (av1, (r1, _, tr1, w1)) = [
        queue(a, ts.ravel(), age) for a in q
    ]
    assert np.array_equal(av0 & av1, seen)

    def need(r, w, tr):
        return (r < cap) & (w == 0) & (tr > 0)

    a, b = need(r0, w0, tr0), need(r1, w1, tr1)
    # Complementary measures. "vacancy" includes cases when the other D
    # has no queued request, while "strict" requires such a request.
    return (
        seen.reshape(ts.shape),
        y.reshape(ts.shape),
        (seen * ((a & ~b).astype(int) - (b & ~a).astype(int))).reshape(ts.shape),
    )


def evaluate(path, opts):
    with np.load(path) as z:
        x = z["x"]
        q = [z["q0"], z["q1"]]
    (cap,) = {int(a[:, 1].max()) for a in q}
    pairs0 = pairs(x, q, cap, opts)
    if not pairs0:
        return
    head, other, fresh, flip = zip(*pairs0)
    hx, ox = x[list(head)], x[list(other)]
    lead = hx[:, 6]
    sign = 2 * hx[:, 0] - 1
    follow = ox[:, 6] - lead
    # Post-decision outcomes use the *original* time series.
    horizons = np.arange(0, 8.01, 0.25)
    seen, y, vacant = label(q, lead[:, None], cap, opts.age, horizons[None, :])
    # Keep full observations paired. Comparisons at single instants
    # require both decoder gauges fresh as in the original report replay.
    for mode in sorted(flip[0]):
        swap = np.array([f[mode] for f in flip], dtype=bool)
        for window0 in ("0", "1", "3", "5", "8", "1-5", "3-8", "until"):
            if window0 == "until":
                mask = (horizons[None, :] >= 1) & (horizons[None, :] < follow[:, None])
            elif "-" in window0:
                lo, hi = map(int, window0.split("-"))
                mask = (horizons >= lo) & (horizons < hi)
            else:
                mask = horizons == int(window0)
            raw = swap[:, None] & mask
            chosen = raw & seen
            strict = chosen * sign[:, None] * y
            broad = chosen * sign[:, None] * vacant
            yield dict(
                run=path.name.split(".")[0],
                cap=cap,
                policy=mode,
                span=window0,
                decisions=len(swap),
                both_reports=sum(fresh),
                swaps=swap.sum(),
                states=raw.sum(),
                seen=chosen.sum(),
                good=(strict > 0).sum(),
                bad=(strict < 0).sum(),
                toward=(broad > 0).sum(),
                away=(broad < 0).sum(),
                net=strict.sum().astype(int),
                net_vacant=broad.sum().astype(int),
                faster=((ox[:, 5] - ox[:, 6] < hx[:, 5] - hx[:, 6]) & swap).sum(),
                wait_change=round(
                    (ox[swap, 5] - ox[swap, 6] - hx[swap, 5] + hx[swap, 6]).sum(), 3
                ),
                shorter=(swap & (ox[:, 11] < hx[:, 11])).sum(),
                token_shift=int((ox[swap, 11] - hx[swap, 11]).sum()),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--age", type=float, default=0.5)
    p.add_argument("--margin", type=float, default=0.05)
    p.add_argument("--arrival", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--stages", type=int, default=8)
    p.add_argument("--penalty", type=int, default=4096)
    a = p.parse_args()
    assert min(a.stages, a.age, a.penalty) > 0 and a.margin >= 0
    out = None
    for path in a.paths:
        for row in evaluate(path, a):
            if not out:
                out = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                out.writeheader()
            out.writerow(row)
        sys.stdout.flush()
