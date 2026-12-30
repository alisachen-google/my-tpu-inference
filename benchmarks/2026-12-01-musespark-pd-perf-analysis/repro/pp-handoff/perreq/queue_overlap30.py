"""Compare scheduler counters with TP8 execution in shared UTC intervals.

All stages are measured in scheduler wall seconds. Sum over workers and
ranks BEFORE taking a bound so that no assumed assignment of TP ranks or
replicas to execution tracks is needed. This needs exactly one process per
track, no counter resets, and a bound on scrape/clock displacement. An
overlap is not a latency decomposition or a causal speedup estimate.
"""

import argparse
import gzip
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from phase_tail30 import cumulative


def counters(stream, start, stop):
    series = defaultdict(dict)
    workers = set()
    for line in stream:
        stamp, worker, metric, value = line.rstrip().split(" ", 3)
        stamp = int(stamp)
        if not worker.startswith("decode") or not start <= stamp <= stop:
            continue
        name = metric.split("{")[0]
        if not name.startswith("sglang:scheduler_"):
            continue
        info = dict(re.findall(r'([a-z_]+)="([^"]+)"', metric))
        if name.endswith("stage_seconds_total"):
            key = info["category"], info["forward_overlap"]
        elif name.endswith("iterations_total"):
            key = "iterations", ""
        elif name.endswith("idle_seconds_total"):
            key = "scheduler_idle", ""
        else:
            continue
        workers.add(worker)
        index = worker, int(info["tp_rank"]), *key
        if stamp in series[index]:
            raise ValueError("Duplicate counter sample")
        series[index][stamp] = float(value)
    if not workers:
        raise ValueError("No scheduler records")
    return series, workers


def intervals(series, workers, guard):
    common = sorted(set.intersection(*(set(v) for v in series.values())))
    if len(common) < 3:
        raise ValueError("Insufficient simultaneous scrapes")
    expected = {(w, r) for w in workers for r in range(8)}
    out = defaultdict(lambda: defaultdict(float))
    for (w, r, stage, tag), samples in series.items():
        delta = np.diff([samples[k] for k in common])
        if np.any(delta < 0) or not np.all(np.isfinite(delta)):
            raise ValueError("Counter decrease or non-finite value")
        out[w, r][stage] += delta
    if set(out) != expected:
        raise ValueError("Unexpected scheduler ranks")
    for per_rank in out.values():
        if not {"iterations", "scheduler_idle", "process_queue"} <= set(per_rank):
            raise ValueError("Missing queue counters")
        wall = sum(
            v
            for name, v in per_rank.items()
            if name not in ("iterations", "scheduler_idle")
        )
        if np.max(np.abs(wall - np.diff(common))) > 2 * guard:
            raise ValueError("Counter wall time inconsistent with scrape displacement")
    combined = {
        k: sum(row[k] for row in out.values()) / len(out)
        for k in ("iterations", "process_queue", "scheduler_idle")
    }
    return np.array(common), combined


def devices(traces, edges):
    """Exact area under the observed draft and target intervals per track."""
    times = defaultdict(float)
    for x in traces:
        assert x.shape[1] == 8 and x.shape[2] >= 4
        for r in range(8):
            a = x[:, r, :4].reshape(-1, 2)
            valid = a[(a[:, 0] != 0) | (a[:, 1] != 0)]
            assert np.all(valid[:, 0] > 0) and np.all(valid[:, 0] < valid[:, 1])
            assert np.all(valid[1:, 0] >= valid[:-1, 1])
            for v, k in ((0, "draft"), (2, "target")):
                s = x[:, r, v : v + 2]
                s = s[s[:, 0] != 0]
                area = cumulative(s[:, 0], s[:, 1], edges)
                times[k] += np.diff(area) / 1e6
                if k == "target":
                    times["steps"] += np.diff(np.searchsorted(s[:, 0], edges))
    return {k: v / (8 * len(traces)) for k, v in times.items()}


def span(queue, device, elapsed, guard):
    # Assume every stage sample was recorded within guard seconds of its stamp.
    # Two boundary strips enlarge the available wall time. Empty or unpaired
    # device segments are counted entirely against the overlap lower bound.
    return max(0, queue + device - (elapsed + 2 * guard))


def report(name, data, cache, guard):
    meta = json.loads(Path("stall", name + ".digest.json").read_text())
    start = (
        datetime.fromisoformat(meta["time"]).replace(tzinfo=timezone.utc).timestamp()
    )
    epoch = start // 86400 * 86400
    stop = start + meta["secs"] - 30
    assert stop < epoch + 86400 and guard > 0
    with gzip.open(data, "rt") as stream:
        series, workers = counters(stream, start + 5, stop)
    common, stats = intervals(series, workers, guard)
    files = sorted(cache.glob(name + ".decode*.rank29.npy"))
    if len(files) != len(workers):
        raise ValueError("Worker and trace counts disagree")
    edges = (common - epoch) * 1e6
    stats.update(devices([np.load(f, mmap_mode="r") for f in files], edges))
    stats["wall"] = np.diff(common)
    # Selection uses only the trace and iteration counters.
    fraction = stats["steps"] / stats["iterations"]
    for label, ix in (
        ("all", np.ones(len(fraction), dtype=bool)),
        ("active", fraction >= 0.9),
        ("less-active", fraction < 0.9),
    ):
        indices = np.flatnonzero(ix)
        if not len(indices):
            continue
        blocks = 1 + int((np.diff(indices) > 1).sum())
        v = {k: a[ix].sum() for k, a in stats.items()}
        measure = v["target"] + v["draft"]
        q = v["process_queue"]
        lower = span(q, measure, v["wall"], guard * blocks)
        assert 0 <= lower <= q and v["steps"] > 0
        print(
            name,
            label,
            len(indices),
            "blocks",
            blocks,
            "guard",
            guard,
            "wall",
            v["wall"],
            "iters",
            round(v["iterations"]),
            "target calls",
            round(v["steps"]),
            "seconds",
            *(
                round(v[k], 2)
                for k in ("process_queue", "scheduler_idle", "target", "draft")
            ),
            "ms per iteration",
            round(1000 * q / v["iterations"], 3),
            "min overlap s, %",
            round(lower, 2),
            round(100 * lower / q, 2),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("data", type=Path)
    ap.add_argument("cache", type=Path)
    ap.add_argument("--guard", type=float, default=3)
    p = ap.parse_args()
    report(p.name, p.data, p.cache, p.guard)
