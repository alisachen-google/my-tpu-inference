"""Local pressure screen for detaching a continuation for one PP iteration.

No future pressure is used to select requests. The observed cohorts, transfer
readiness and actual batch shapes are evaluation labels, not a way to make
live decisions. Simulate the extra launch and ensuing work, not only the
shorter first step.
"""

import sys
import csv
from pathlib import Path
import numpy as np
from pp7_neighbor_cost import ends
from pp_share_padding import model, records, timing
from pp_reports_replay import snapshot
from pp_prefill_demand import queue


def signals(x, g, cap, start, cut=0.020):
    reports = snapshot(x, g, cap, 0.5)
    events = sorted((x[j, k], k, j) for k in (3, 4) for j in range(len(x)))
    k = 0
    pressure = np.full((len(start), 2), 99)
    h = np.array([99, 99])
    for i, now in enumerate(start - cut):
        while k < len(events) and events[k][0] < now:
            _, what, j = events[k]
            peer = int(x[j, 0])
            if what == 3:
                h[peer] = 2 * reports[j] if reports[j] is not None else 99
            else:
                h[peer] += 1
            k += 1
        pressure[i] = h
    # More timely than the in-flight report, still observed before dispatch.
    actual = []
    for d in (0, 1):
        valid, (running, _, tr, ready) = queue(g[d], start - cut, 0.5)
        actual.append(valid & (running < cap) & (tr > 0) & (ready == 0))
    return pressure, np.column_stack(actual)


def costs(v):
    host, run, done, prev = v.transpose((2, 0, 1))
    ready = np.column_stack((np.r_[prev[:12, 0], done[:-12, 7]], done[:, :7]))
    lag = run - np.maximum(ready, prev)
    assert np.min(lag[12:]) >= -1e-8
    duration = done - run
    return host, done, duration, lag


def issue(old, lag, svc, bound):
    prev = old[-1]
    here = max(prev[0], old[-12][-1], bound) + lag[0] + svc[0]
    step = [here]
    for j in range(1, 8):
        here = max(here, prev[j]) + lag[j] + svc[j]
        step.append(here)
    old.append(step)
    return here


def follow(c, extra, i, short, long, horizon=24, anchor=False):
    host, done, duration, lag = c
    old = list(done[i - 12 : i])
    now = issue(old, lag[i], duration[i] * short, -np.inf)
    head = now - done[i, -1]
    if long:
        now = issue(old, extra, duration[i] * long, -np.inf)
    delays = [now - done[i, -1]]
    for j in range(i + 1, i + horizon + 1):
        stamp = done[j, 0] - duration[j, 0] - lag[j, 0] if anchor else -np.inf
        now = issue(old, lag[j], duration[j], stamp)
        delays.append(now - done[j, -1])
    return head, np.array(delays)


def recovery(c, i, short, long, horizon=24):
    """Stress tests. Zero launch overhead for the extra long step. In the
    first replay reuse the observed PP0 gap. In the second, consume all stage
    gaps as slack, bounded below by the original launch of each program.
    """
    host, done, duration, lag = c
    old = list(done[i - 12 : i])
    issue(old, lag[i], duration[i] * short, -np.inf)
    issue(old, np.zeros(8), duration[i] * long, -np.inf)
    lost = []
    for all_stages in (False, True):
        state = old.copy()
        v = []
        for k in range(i + 1, i + 1 + horizon):
            prev = state[-1]
            bound = done[k] - duration[k]
            ready = max(prev[0], state[-12][-1])
            y = [max(bound[0], ready) + duration[k, 0]]
            for f in range(1, 8):
                t = max(y[-1], prev[f])
                t = max(t, bound[f]) if all_stages else max(bound[f], t + lag[k, f])
                y.append(t + duration[k, f])
            state.append(y)
            v.append(y[-1] - done[k, -1])
        lost.append(np.array(v))
    return lost


def screen(n, table, base, geometry, mass):
    r = dict(np.load(table / (n + ".rows.npz")))
    z = dict(np.load(base / (n + ".ext.npz")))
    m = dict(np.load(mass / (n + ".edge.mass.npz")))
    v = np.load(geometry / (n + ".stages.npz"))["v"]
    x, a = z["x"], z["ages"]
    day = int(x[0, 1] // 86400) * 86400
    g = [z["q0"], z["q1"]]
    cap = int(g[0][:, 1].max())
    b, rows, holders = records(r)
    ok = m["valid"]
    end, ns = ends(rows, x, a, ok)
    info = {}
    for row, age in zip(np.flatnonzero(ok), a[ok]):
        u = int(age[0])
        w = int(age[1])
        candidates = [
            k
            for pi, wi, k in rows[w]
            if k in end
            and end[k] == x[row, 7]
            and ns[k] == (u, w)
            and any(p0 == x[row, 9] + x[row, 10] and j == k for p0, w0, j in rows[u])
        ]
        assert len(candidates) == 1
        info[candidates[0]] = row
    pressure, gauges = signals(x, g, cap, b[:, 0] + day)
    timing_model = model(r)
    c = costs(v)
    lag = c[3]
    extra = np.median(lag[12:], axis=0)
    finishes = np.bincount(a[ok, 1].astype(int), minlength=len(b))
    cells = []
    for j, blocks in holders.items():
        for i, (p, w) in blocks.items():
            if (
                i < 12
                or i + 24 >= len(b)
                or i - 1 not in blocks
                or i + 1 not in blocks
                or b[i, 1] < 2
            ):
                continue
            other = [(pi, wi, k) for pi, wi, k in rows[i] if k != j]
            if any(k not in info or ns[k] != (i, i) for pi, wi, k in other):
                continue
            indices = [info[k] for pi, wi, k in other]
            if any(x[key, 3] >= b[i, 0] + day - 0.020 for key in indices):
                continue
            peers = x[indices, 0].astype(int)
            score = min(pressure[i, peers])
            ov = bool(np.any(gauges[i, peers]))
            before = timing(timing_model, p, w, other)
            left = timing(timing_model, 0, 0, other)
            right = timing(timing_model, p, w, [])
            if i % 100 == 0:
                check, drift = follow(c, extra, i, 1.0, 0)
                assert max(abs(check), np.max(abs(drift))) < 1e-6
            head, delays = follow(c, extra, i, left / before, right / before)
            slow, free = recovery(c, i, left / before, right / before)
            assert head <= 1e-5
            assert free.min() > -1e-6 and np.max(free - slow) < 1e-6
            idle = m["total"][indices].sum()
            cells.append(
                dict(
                    gauge=ov,
                    urgent=score < 0,
                    severe=score <= -2,
                    big=right >= left * 2,
                    multiple=len(other) > 1,
                    capacity=float(idle),
                    now=len(other),
                    exposed=idle > 1e-6,
                    lead=-head,
                    benefit=-head * len(other),
                    max_gain=min(-head * len(other), idle),
                    extra=left + right - before,
                    soft=slow[-1],
                    free=free[-1],
                    soft_more=slow[-1] > 0.0001,
                    free_more=free[-1] > 0.0001,
                    soft_over=slow[-1] > 0.05,
                    free_over=free[-1] > 0.05,
                    soft_loss=float(slow @ finishes[i + 1 : i + 25]),
                    free_loss=float(free @ finishes[i + 1 : i + 25]),
                    next=delays[1],
                    last=delays[-1],
                    d8=delays[8],
                    d12=delays[12],
                    other_loss=float(delays[1:] @ finishes[i + 1 : i + 25]),
                    worse=delays[-1] > 0.0001,
                    over=delays[-1] > 0.05,
                    token=int(sum(wi for pi, wi, k in other)),
                )
            )
    masks = {
        "all": lambda r: True,
        "gauge": lambda r: r["gauge"],
        "stale": lambda r: r["urgent"],
        "severe": lambda r: r["severe"],
        "big": lambda r: r["big"],
        "mixed": lambda r: r["multiple"],
        "gauge_big": lambda r: r["big"] and r["gauge"],
        "severe_big": lambda r: r["severe"] and r["big"],
        "multi_big": lambda r: r["multiple"] and r["big"],
    }
    for name, eligible in masks.items():
        cohort = [r for r in cells if eligible(r)]
        yield dict(
            run=n,
            rule=name,
            n=len(cohort),
            **{k: round(sum(r[k] for r in cohort), 6) for k in cells[0]},
        )


if __name__ == "__main__":
    roots = list(map(Path, sys.argv[1:5]))
    w = None
    for n in sys.argv[5:]:
        for row in screen(n, *roots):
            if w is None:
                w = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                w.writeheader()
            w.writerow(row)
