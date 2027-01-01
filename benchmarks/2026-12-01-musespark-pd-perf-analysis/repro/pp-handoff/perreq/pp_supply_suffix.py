"""Simulate within-decoder choices on aligned long and short PP0 launches.

The bootstrap hit is known at the time of priority selection, the later
hit, stage time and first response are evaluation labels only. The request
set is inferred from future dispatch. The trace cannot tell which requests
remained blocked, so include multiple exclusion margins and head rules.
"""

from collections import defaultdict, Counter
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
from pp_prefill_demand import queue
from pp_reports_replay import load, snapshot
from pp_suffix_order import choose, users


def pick(indices, head, rank, work, rem, kind, bound):
    def size(i):
        if kind == "both":
            return max(work[i], rem[i])
        if kind == "sum":
            return work[i] + rem[i]
        if kind == "prefill":
            return work[i]
        return rem[i]

    pending = size(head)
    if not pending:
        return head
    answer, low = head, rank[head] + pending
    for i in indices:
        if i == head or rank[i] > bound:
            continue
        length = size(i)
        if 2 * length > pending:
            continue
        if kind == "guard" and work[i] > work[head]:
            continue
        if kind == "double" and 2 * work[i] > work[head]:
            continue
        if kind == "trade" and work[i] - work[head] > (pending - length) / 2:
            continue
        if kind == "both" and rem[i] > rem[head]:
            continue
        score = rank[i] + length
        if score < low:
            answer, low = i, score
    return answer


def pairs(x, g, ages, cap, opts, policies):
    m = ages[:, 0] >= 0
    first = ages[:, 2]
    reports = snapshot(x, g, cap, opts.age)
    known = m & (first >= x[:, 3]) & (first <= x[:, 4]) & (ages[:, 5] <= x[:, 5])
    assert (known == m).all()
    actors = [
        (p, p.DecodeService(opts.stages), users(x, opts.arrival, 256)) for p in policies
    ]
    ref = actors[0][2]

    def key(req):
        return True, req.arrival_seq * opts.penalty - len(req.origin_input_ids)

    rank = np.array([key(r)[1] for r in ref])
    work = np.maximum(x[:, 7] - ages[:, 6], 1)
    rem = x[:, 7] - ages[:, 7]
    assert all(
        rem[j] == len(ref[j].origin_input_ids) - ref[j].disagg_decode_prefix_len
        for j in np.flatnonzero(known)
    )
    events = sorted((r[col], col, i) for i, r in enumerate(x) for col in (3, 4))
    ptr = 0
    groups = defaultdict(list)
    for i in np.flatnonzero(known):
        groups[first[i]].append(i)
    left, right = x[:, 1].min() + 60, x[:, 1].max() - 60
    for when, fired in sorted(groups.items()):
        if len(fired) != 1 and opts.solo:
            continue
        now = when - opts.lag
        if not left <= now < right:
            continue
        h = min(fired, key=lambda j: (rank[j], ref[j].arrival_seq))
        if not all(x[j, 3] < now for j in fired):
            continue
        while ptr < len(events) and events[ptr][0] < now:
            _, col, k = events[ptr]
            for _, s, r in actors:
                if col == 3:
                    s.bootstrap(r[k], reports[k])
                else:
                    s.checkpoint(r[k])
            ptr += 1
        waiting = np.flatnonzero(known & (x[:, 3] < now) & (first > when + opts.margin))
        if not len(waiting) or np.any(rank[waiting] < rank[h]):
            continue
        indices = sorted([h, *waiting], key=lambda j: ref[j].arrival_seq)
        if ref[h].arrival_seq != min(
            (ref[j].arrival_seq for j in indices if rank[j] == rank[h])
        ):
            continue
        chosen = [
            choose(p, s, [r[k] for k in indices], key, opts.penalty)
            for p, s, r in actors
        ]
        assert x[chosen[0], 0] == x[chosen[1], 0]
        r = chosen[0]
        d = int(x[r, 0])
        last = dict(actors[0][1].reports).get(f"D{d}")
        if last is None or last >= 0:
            assert chosen[0] == chosen[1]
            continue
        scoped = [j for j in indices if x[j, 0] == d]
        if len(scoped) < 2:
            continue
        upper = rank[h] + 4 * opts.stages * opts.penalty
        choices = {
            k: pick(scoped, r, rank, work, rem, k, upper)
            for k in ("send", "guard", "double", "both", "sum", "trade", "prefill")
        }
        assert choices["send"] == chosen[1]
        assert all(
            x[i, 0] == d and rank[h] <= rank[i] <= upper for i in choices.values()
        )
        choices["default"] = r
        if len(policies) > 2:
            j = chosen[2]
            assert j == choices[opts.verify]
        yield h, now, choices


def report(path, opts, policies):
    with np.load(path) as z:
        x = z["x"]
        g = [z["q0"], z["q1"]]
        a = z["ages"]
    (cap,) = {int(q[:, 1].max()) for q in g}
    cases = list(pairs(x, g, a, cap, opts, policies))
    if not cases:
        return
    when = np.array([t for h, t, c in cases])
    p = x[:, 7] - x[:, 9] - x[:, 10]
    guess = x[:, 7] - a[:, 6]
    delta = x[:, 9] + x[:, 10] - a[:, 6]
    final = a[:, 5] - a[:, 2]
    after = x[:, 5] - a[:, 2]
    supply = [queue(q, when, opts.age) for q in g]
    for origin in ("default", "send"):
        left = np.array([c[origin] for h, t, c in cases])
        for rule in cases[0][-1]:
            if rule == origin or rule == "default":
                continue
            right = np.array([c[rule] for h, t, c in cases])
            for bucket in ["all", "unique"]:
                used = set()
                stat = Counter()
                latency = []
                for k, (i, j) in enumerate(zip(left, right)):
                    if i == j:
                        continue
                    if bucket == "unique" and used.intersection((i, j)):
                        continue
                    used.update((i, j))
                    seen, (run, _, tr, ready) = supply[int(x[i, 0])]
                    vacancy = seen[k] and run[k] < cap and tr[k] > 0 and not ready[k]
                    better = final[j] < final[i]
                    latency.append(final[j] - final[i])
                    event = dict(
                        changes=1,
                        earlier=better,
                        faster=after[j] < after[i],
                        seen=seen[k],
                        vacancy=vacancy,
                        vacant_earlier=vacancy and better,
                        arrival=x[j, 5] - a[j, 2] - x[i, 5] + a[i, 2],
                        stage=final[j] - final[i],
                        less_p=p[j] < p[i],
                        sent=x[j, 11] - x[i, 11],
                        work=p[j] - p[i],
                        boot=guess[j] - guess[i],
                        gain=delta[j] - delta[i],
                        was_short=p[i] < 4096,
                        now_short=p[j] < 4096,
                        later_gain=delta[j] > 0,
                        later_loss=delta[j] < 0,
                        large_miss=guess[j] - p[j] >= 4096,
                        late=a[j, 2] - x[j, 3] > 5,
                        earlier_long=better and a[j, 2] - x[j, 3] > 5,
                    )
                    stat.update({k: float(v) for k, v in event.items()})
                assert stat["earlier"] == sum(d < 0 for d in latency) and stat[
                    "changes"
                ] == len(latency)
                assert (
                    stat["vacant_earlier"]
                    <= stat["vacancy"]
                    <= stat["seen"]
                    <= stat["changes"]
                )
                yield dict(
                    run=path.name.split(".")[0],
                    control=origin,
                    arm=rule,
                    group=bucket,
                    eligible=len(cases),
                    **{
                        k: round(float(stat[k]), 6)
                        for k in "changes earlier faster seen vacancy vacant_earlier arrival stage less_p sent work boot gain was_short now_short later_gain later_loss large_miss late earlier_long".split()
                    },
                    median=round(float(np.median(latency)), 6) if latency else "",
                )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("parent", type=Path)
    a.add_argument("send", type=Path)
    a.add_argument("paths", nargs="+", type=Path)
    a.add_argument("--candidate", type=Path)
    a.add_argument("--verify")
    a.add_argument("--lag", type=float, default=0.02)
    a.add_argument("--margin", type=float, default=0.25)
    a.add_argument("--age", type=float, default=0.5)
    a.add_argument("--arrival", type=int, choices=[1, 2, 3], default=1)
    a.add_argument("--stages", type=int, default=8)
    a.add_argument("--penalty", type=int, default=4096)
    a.add_argument("--solo", action="store_true")
    opts = a.parse_args()
    assert (
        min(opts.age, opts.stages, opts.penalty) > 0 and min(opts.lag, opts.margin) >= 0
    )
    pols = [load(t) for t in [opts.parent, opts.send, opts.candidate] if t]
    w = None
    for path in opts.paths:
        for row in report(path, opts, pols):
            if not w:
                w = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                w.writeheader()
            w.writerow(row)
        sys.stdout.flush()
