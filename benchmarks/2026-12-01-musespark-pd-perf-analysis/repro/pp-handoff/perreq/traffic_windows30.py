"""Inspect five-minute edges and pressure inside a full AgentX hour.

Use with the same trusted block index as kvcauses.py, perreq files and
feed30 second samples. Counts start at the first measured request, with a
separate drain. Stage samples are weighted by covered portions of UTC seconds.
A long gap or block match is a proxy. Neither proves a cache eviction.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import kvcauses as kv
from paired_recency import history


def exposure(starts, ends, a, b):
    return np.maximum(0, np.minimum(ends, b) - np.maximum(starts, a))


def stage_means(feed, a, b):
    assert np.all(np.diff(feed[:, 0]) > 0)
    weights = exposure(feed[:, 0], feed[:, 0] + 1, a, b)
    known = weights.sum()
    assert 0 <= known <= b - a + 1e-5
    if not known:
        return dict(sampled_s=0)
    workers = feed[:, 7:].reshape(len(feed), -1, 9)
    live = np.average(workers.mean(axis=1), weights=weights, axis=0)
    return dict(
        sampled_s=known,
        p_busy=np.average(feed[:, 1], weights=weights),
        d_running=live[0],
        d_pre=live[1],
        d_transfer=live[2],
        d_ready=live[3],
        d_full=live[4],
    )


def partition(t, groups, cause, feed, chips, a, b):
    """t uses seconds from first send. Groups encode old, recent or no prior turn."""
    assert b > a and chips > 0
    opened = (a <= t[:, 0]) & (t[:, 0] < b)
    done = (a < t[:, 1]) & (t[:, 1] <= b)
    life = exposure(t[:, 0], t[:, 1], a, b)
    section = (cause[:, 0] >= a) & (cause[:, 0] < b)
    n = cause[section]
    valid = t[done & (t[:, 6] > 0), 6]
    new = t[opened, 4]
    info = dict(
        l=a,
        r=b,
        count=len(new),
        completed=int(done.sum()),
        concurrent=life.sum() / (b - a),
        tpc=t[done, 2:4].sum() / (b - a) / chips,
        opc=t[done, 3].sum() / (b - a) / chips,
        speed=np.quantile(valid, 0.10) if len(valid) else None,
        fresh=int(new.sum()),
        old_fresh=int(t[opened & (groups == 1), 4].sum()),
        old_count=int((opened & (groups == 1)).sum()),
        missing_prior=int(t[opened & (groups == -1), 4].sum()),
        indexed=len(n),
        indexed_fresh=int(n[:, 1].sum()),
        single_candidates=int((n[:, 2] == 1).sum()),
        no_candidate=int((n[:, 2] == 0).sum()),
        **{k: int(n[:, 3 + i].sum()) for i, k in enumerate(kv.CAUSES)},
        **stage_means(feed, a, b),
    )
    assert sum(info[k] for k in kv.CAUSES) == info["indexed_fresh"]
    return info


def compute(name, file, chips, step=300):
    path = Path("perreq", name + ".jsonl")
    turns, previous = history(path)
    t = np.array(list(turns.values()), float)
    assert np.isfinite(t).all() and (t[:, 1] > t[:, 0]).all()
    first = t[:, 0].min()
    t[:, :2] -= first
    end = t[:, 1].max()
    assert end >= 3599 and 0 < step < 1800
    groups = np.array(
        [int(previous[key][1] >= 120) if key in previous else -1 for key in turns]
    )
    rows = []

    def observe(start, finish, fresh, n, x):
        rows.append([start - first, fresh, n, *(x.get(k, 0) for k in kv.CAUSES)])

    stats = kv.split(name, kv.Trace(), observe)
    causes = np.array(rows, float)
    assert len(causes) == stats["requests"]
    feed = np.load(file, allow_pickle=False).copy()
    assert feed.shape[1] == 7 + 9 * (chips // 4 - 1) and chips % 4 == 0
    feed[:, 0] -= first % 86400
    assert -2 <= feed[0, 0] < end and feed[-1, 0] < end + 2
    edges = sorted(set((0, step, 3600 - step, min(3600, end), end)))
    full = partition(t, groups, causes, feed, chips, 0, end)
    parts = [
        partition(t, groups, causes, feed, chips, x, y)
        for x, y in zip(edges, edges[1:])
    ]
    for metric in (
        "count",
        "completed",
        "fresh",
        "indexed_fresh",
        "old_fresh",
        "old_count",
        *kv.CAUSES,
    ):
        assert full[metric] == sum(m[metric] for m in parts)
    for metric in ("concurrent", "tpc", "opc"):
        assert np.isclose(
            full[metric] * end, sum(m[metric] * (m["r"] - m["l"]) for m in parts)
        )
    return [full, *parts]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("feed", type=Path)
    parser.add_argument("--chips", type=int, default=12)
    parser.add_argument("--step", type=int, default=300)
    args = parser.parse_args()
    print(
        json.dumps(
            compute(args.run, args.feed, args.chips, args.step),
            indent=2,
            allow_nan=False,
        )
    )
