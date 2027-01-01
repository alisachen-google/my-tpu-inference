"""D service replay with bounded concurrent roots, non-overlapping turns and fixed P latencies.

Use historical service requirements only in the simulator, never for admission.
The service clock is continuous, not cycle-quantized. Do not publish simulated results as real TPU measurements.
"""

from collections import deque
from heapq import heappop, heappush
from itertools import islice
import numpy as np
from pp_serve_clock import service


def exercise(
    x,
    work,
    table,
    plan,
    side,
    cap,
    budget=0,
    floor=2,
    proportional=False,
    handicap=4096,
    width=16,
    pressure=1.0,
    startup=1.0,
    replicas=2,
    root_cap=None,
    gates=None,
):
    size = len(x)
    roots = plan.roots
    degree = plan.degree.copy()
    remaining = [len(g) for g in plan.groups]
    assert len(remaining) > 0 and width > 0 and pressure > 0 and startup > 0
    root_cap = plan.cap if root_cap is None else root_cap
    assert 0 < root_cap <= len(remaining) and 1 <= cap <= max(table)
    submit = [-1.0] * size
    ready = [-1.0] * size
    first = [-1.0] * size
    end = [-1.0] * size
    actual_route = [0.0] * size
    event = []
    finished = 0
    total_roots = 0
    due_root = 0.0
    open_roots = 0
    peak_queued = [0] * replicas
    queue_area = [0.0] * replicas
    active = [[] for _ in range(replicas)]
    queues = [deque() for _ in range(replicas)]
    last = [0.0] * replicas
    advance = [0.0] * replicas
    at = [float("inf")] * replicas
    ticks = [None] * replicas
    prompt = [0] * replicas
    rows = [0.0] * (cap + 1)
    clipped = 0.0
    blocked = 0
    parent_delay = (x[:, 3] - x[:, 1]).tolist()
    through_route = (x[:, 2] - x[:, 1]).tolist()
    lengths = x[:, 5].astype(int).tolist()
    demands = work.tolist()
    sides = side.astype(int).tolist()
    assert set(sides) == set(range(replicas))
    # Reassign intake order on each replica as the client release times move.
    # Clamp small negative differences between router and client clocks.
    assert min(through_route) > -0.001
    counts = [0] * replicas
    priorities = [None] * size

    def release_ready(j):
        if gates is not None:
            prev = gates.after[j]
            if prev >= 0:
                if end[prev] < 0:
                    return
                ready[j] = max(ready[j], end[prev] + gates.turn[j])
        assert submit[j] >= 0 and ready[j] >= actual_route[j]
        heappush(event, (ready[j], 1, actual_route[j], j))

    def issue(j, t):
        assert submit[j] < 0 and degree[j] == 0
        submit[j] = t + plan.gap[j] / pressure
        ready[j] = submit[j] + parent_delay[j] * startup
        actual_route[j] = submit[j] + max(0.0, through_route[j]) * startup
        assert submit[j] <= actual_route[j] <= ready[j]
        heappush(event, (actual_route[j], 0, actual_route[j], j))
        if gates is not None:
            ready[j] = max(actual_route[j], ready[j] - gates.reclaim[j])
        release_ready(j)

    def launch_roots(t):
        nonlocal total_roots, due_root, open_roots
        while total_roots < len(remaining) and open_roots < root_cap:
            r = total_roots
            due_root = max(due_root, t) + plan.openings[r] / pressure
            for j in plan.seeds[r]:
                issue(j, due_root)
            total_roots += 1
            open_roots += 1

    def complete(j, t):
        nonlocal finished, open_roots
        assert end[j] < 0 and first[j] >= 0
        end[j] = t
        if gates is not None:
            for child in gates.children[j]:
                if submit[child] >= 0:
                    release_ready(child)
        finished += 1
        root = roots[j]
        remaining[root] -= 1
        if not remaining[root]:
            open_roots -= 1
            launch_roots(t)
        for v in plan.children[j]:
            assert roots[v] == root
            degree[v] -= 1
            assert degree[v] >= 0
            if not degree[v]:
                issue(v, t)

    launch_roots(0.0)
    now = 0.0
    while finished < size:
        release = event[0][0] if event else float("inf")
        d = min(range(replicas), key=at.__getitem__)
        finishing = at[d] <= release
        if finishing:
            j = -1
            t = at[d]
        else:
            t, kind, _, j = heappop(event)
            d = sides[j]
            if kind == 0:
                assert t >= now - 1e-9 and priorities[j] is None
                now = t
                priorities[j] = handicap * counts[d] - lengths[j]
                counts[d] += 1
                continue
            assert priorities[j] is not None
        assert now <= t + 1e-9 and t < float("inf"), (now, t, d, finished, len(event))
        now = t
        live = active[d]
        waiting = queues[d]
        elapsed = t - last[d]
        queue_area[d] += elapsed * len(waiting)
        if live:
            scale, clip = ticks[d]
            rows[len(live)] += elapsed
            clipped += elapsed * clip
            if finishing:
                advance[d] = live[0][0]
            else:
                advance[d] += elapsed / scale
        last[d] = t
        if finishing:
            while live and live[0][0] <= advance[d] + 1e-8:
                _, i = heappop(live)
                prompt[d] -= lengths[i]
                complete(i, t)
        elif demands[j] > 0:
            waiting.append(j)
        else:
            first[j] = t
            complete(j, t)
        while waiting and len(live) < cap:
            if handicap < 0 or len(waiting) == 1:
                k = waiting[0]
            else:
                k = min(islice(waiting, width), key=priorities.__getitem__)
            new = prompt[d] + lengths[k]
            if budget and len(live) >= floor:
                if proportional:
                    hold = new * cap > budget * (len(live) + 1)
                else:
                    hold = new > budget
                if hold:
                    blocked += 1
                    break
            waiting.remove(k)
            first[k] = t
            prompt[d] = new
            heappush(live, (advance[d] + demands[k], k))
        peak_queued[d] = max(peak_queued[d], len(waiting))
        if live:
            ticks[d] = service(table, len(live), prompt[d])
            at[d] = t + max(0.0, live[0][0] - advance[d]) * ticks[d][0]
        else:
            at[d] = float("inf")
    assert (
        total_roots == len(remaining)
        and open_roots == sum(remaining) == 0
        and not event
    )
    assert not any(degree) and not any(prompt) and sum(counts) == size
    s, r, f, e = map(np.array, (submit, ready, first, end))
    assert (
        np.all(s >= 0)
        and np.all(r >= s)
        and np.all(f >= r - 1e-8)
        and np.all((e > f) == (work > 0))
    )
    assert abs(float((e - f).sum()) - sum(i * v for i, v in enumerate(rows))) < 1e-4
    assert abs(float((f - r).sum()) - sum(queue_area)) < 1e-4
    return s, r, f, e, np.array(rows), clipped, max(peak_queued), blocked


def report(x, work, out, replicas=2):
    s, r, f, e, rows, clip, peak, blocked = out
    active = x[:, 8] > 0
    duration = e - f
    rates = x[active, 8] * (x[active, 4] - x[active, 3]) / duration[active]
    wait = (f - r)[work > 0]
    chip = 4 * (1 + replicas)
    total = (x[:, 5] + x[:, 6]).sum()
    span = max(e)
    active_roots_delay = s - x[:, 1]
    latest = np.searchsorted(np.sort(e), s, side="right")
    most = np.searchsorted(np.sort(s), s, side="right") - latest
    return dict(
        span=span,
        total=total / (chip * span),
        output=x[:, 6].sum() / (chip * span),
        p90=np.quantile(rates, 0.1),
        median=np.median(rates),
        ttft_p90=np.quantile(f - s, 0.9),
        wait_p90=np.quantile(wait, 0.9),
        wait_max=max(wait),
        peak_queue=peak,
        turns_peak=max(most),
        defer_p50=np.median(active_roots_delay),
        defer_p90=np.quantile(active_roots_delay, 0.9),
        clipped=clip / rows.sum(),
        frac2=rows[2] / rows.sum() if len(rows) > 2 else 0,
        frac3=rows[3] / rows.sum() if len(rows) > 3 else 0,
        full=rows[-1] / rows.sum(),
        blocked=blocked,
    )
