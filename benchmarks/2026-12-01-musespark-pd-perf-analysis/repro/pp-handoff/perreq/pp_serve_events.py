"""Event-time decode sensitivity on fixed AgentX requests. No arrivals inferred
from simulated service. Keep measured demand separate from D saturation.
"""

from collections import deque
from heapq import heappop, heappush

import numpy as np

from pp_serve_clock import service


def schedule(ready, lengths, demand, order, table, cap, floor=None, budget=None):
    """FCFS nonpreemptive rows with a shared per-step work clock.

    Order is a stable list of jobs on one D sorted by earliest release. No
    request's work is available to the admission rule. A larger optional cap
    applies only if the sum of the prompt lengths stays below budget.
    """
    floor = cap if floor is None else floor
    assert 1 <= floor <= cap <= max(table)
    assert floor == cap or budget is not None
    assert all(demand[j] > 0 and lengths[j] >= 0 for j in order)
    first, ends, done, live = {}, {}, [], []
    busy = clipped = area = 0.0
    rows = np.zeros(cap + 1)
    q = deque()
    i = tok = 0
    v = 0.0
    now = ready[order[0]] if len(order) else 0.0
    while i < len(order) or q or live:
        while live and live[0][0] <= v + 1.0e-10:
            goal, j = heappop(live)
            assert abs(v - goal) < 1.0e-6
            tok -= lengths[j]
            ends[j] = now
            done.append(j)
        while i < len(order) and ready[order[i]] <= now:
            q.append(order[i])
            i += 1
        while q and len(live) < cap:
            j = q[0]
            if len(live) >= floor and tok + lengths[j] > budget:
                break
            q.popleft()
            first[j] = now
            tok += lengths[j]
            heappush(live, (v + demand[j], j))
        release = ready[order[i]] if i < len(order) else float("inf")
        if not live:
            assert not q and tok == 0
            if i == len(order):
                break
            now = release
            continue
        n = len(live)
        t, clip = service(table, n, tok)
        stop = now + (live[0][0] - v) * t
        until = min(stop, release)
        dt = until - now
        assert dt >= 0
        busy += dt
        clipped += dt * clip
        rows[n] += dt
        area += dt * n
        v = live[0][0] if stop <= release else v + dt / t
        now = until
    assert len(first) == len(ends) == len(done) == len(order)
    assert abs(sum(ends[j] - first[j] for j in done) - area) < 1.0e-5
    return done, first, ends, busy, clipped, rows


def release(x, speed=1.0, lead=0.0, queued=False):
    # Optional headroom sensitivity to exposing rows sooner. Only rows with
    # strict PP correspondence can shift. Do not advance before PP7 or routing.
    assert speed > 0 and lead >= 0
    eligible = x[:, 11] == 1
    y = x[:, 3].copy()
    if lead:
        limit = np.maximum(x[:, 10], x[:, 2])
        y[eligible] = np.minimum(
            y[eligible], np.maximum(limit[eligible], y[eligible] - lead)
        )
    if queued:
        return np.zeros(len(y)), y
    return y / speed, y


def run(
    x, w, p, labels, cap, speed=1.0, lead=0.0, queued=False, floor=None, budget=None
):
    f, clock = release(x, speed, lead, queued)
    started = f.copy()
    ended = f.copy()
    active = w > 0
    rows = np.zeros(cap + 1)
    times = []
    clipped = 0.0
    # Stable tie breaking by historical first then routing for requests
    # simultaneously offered, including the artificial saturation test.
    order = np.lexsort((x[:, 2], clock, f))
    side = np.asarray(labels)
    replicas = len(np.unique(side))
    assert np.array_equal(np.unique(side), np.arange(replicas))
    lens, demand, ready = x[:, 5].astype(int).tolist(), w.tolist(), f.tolist()
    for d in range(replicas):
        seq = order[(side[order] == d) & active[order]].tolist()
        done, a, b, t, c, r = schedule(ready, lens, demand, seq, p, cap, floor, budget)
        started[done] = [a[j] for j in done]
        ended[done] = [b[j] for j in done]
        times.append(t)
        clipped += c
        rows += r
    assert np.all(started >= f) and np.all((ended > started) == active)
    return started, ended, rows, clipped, np.array(times)


def stats(x, w, out, speed=1.0, lead=0.0, queued=False):
    started, ended, rows, clip, times = out
    f, _ = release(x, speed, lead, queued)
    elapsed = ended - started
    waiting = started - f
    original = x[:, 4] - x[:, 3]
    ok = x[:, 8] > 0
    rates = x[ok, 8] * original[ok] / elapsed[ok]
    span = max(ended)
    busy = times.sum()
    chip = (1 + len(times)) * 4
    total = (x[:, 5] + x[:, 6]).sum()
    outputs = x[:, 6].sum()
    return dict(
        tail_s=span,
        finish_delta_s=span - max(x[:, 4]) / speed if not queued else 0.0,
        busy_s=busy,
        max_busy_s=max(times),
        full_share=rows[-1] / busy,
        mean_rows=elapsed.sum() / busy,
        clip_share=clip / busy,
        demand_at_p90=np.quantile(rates, 0.10),
        p50=np.median(rates),
        queue_mean_s=waiting[w > 0].mean() if not queued else 0.0,
        queue_p90_s=np.quantile(waiting[w > 0], 0.9) if not queued else 0.0,
        queue_p99_s=np.quantile(waiting[w > 0], 0.99) if not queued else 0.0,
        queue_max_s=max(waiting) if not queued else 0.0,
        ttft_p90_s=np.quantile(started - x[:, 1], 0.9)
        if speed == 1.0 and not queued
        else 0.0,
        fixed_total_per_chip=total / (chip * span),
        fixed_output_per_chip=outputs / (chip * span),
    )


def sticky(x, replicas):
    """Sticky new sessions choose the least outstanding original context.

    The only removals visible to a decision have already completed on the
    recorded client clock. This is a placement sensitivity, not MiniLB.
    """
    pins = {}
    held = [0] * replicas
    live = []
    out = np.zeros(len(x), dtype=int)
    for j in np.argsort(x[:, 2], kind="stable"):
        row = x[j]
        while live and live[0][0] <= row[2]:
            _, d, q = heappop(live)
            held[d] -= q
            assert held[d] >= 0
        sid = int(row[14])
        if sid not in pins:
            pins[sid] = min(range(replicas), key=held.__getitem__)
        d = pins[sid]
        out[j] = d
        q = int(row[5]) + 16384
        held[d] += q
        heappush(live, (row[4], d, q))
    return out
