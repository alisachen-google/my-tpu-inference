"""Counterfactual completion→arrival constraints from a profiling trace.

Only integer group indices live in memory. Never export identifiers or input text.
No inference of a true agent DAG from clock proximity.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Plan:
    roots: list
    groups: list
    seeds: list
    children: list
    degree: list
    gap: list
    openings: list
    cap: int
    shifted: int


def root_map(path: Path, clients, n):
    marks = []
    with (path / (n + ".jsonl")).open() as f:
        for raw in f:
            d = json.loads(raw)["metadata"]
            if d["benchmark_phase"] == "profiling" and not d.get("was_cancelled"):
                marks.append(
                    (
                        d["request_start_ns"],
                        d["request_end_ns"],
                        d["root_correlation_id"],
                        d["x_correlation_id"],
                    )
                )
    marks.sort(key=lambda a: a[0])
    original = np.load(clients / (n + ".clients.npy"))
    assert len(marks) == len(original)
    ids = {}
    seen = {}
    roots = []
    for (b, e, r, c), row in zip(marks, original, strict=True):
        assert b / 1e9 == row[1] and e / 1e9 == row[4]
        assert seen.setdefault(c, len(seen)) == row[14]
        roots.append(ids.setdefault(r, len(ids)))
    return roots


def plan(x, roots, mode):
    assert mode in ("barrier", "chain", "near")
    groups = [[] for _ in range(max(roots) + 1)]
    for j, r in enumerate(roots):
        groups[r].append(j)
    seeds = [[] for _ in groups]
    children = [[] for _ in roots]
    degree = [0] * len(roots)
    gap = [0.0] * len(roots)
    starts = x[:, 1].tolist()
    ends = x[:, 4].tolist()
    first = np.array([starts[g[0]] for g in groups])
    last = np.array([max(ends[j] for j in g) for g in groups])
    assert np.all(np.diff(first) >= 0)
    departures = np.sort(last)
    active = np.arange(1, len(groups) + 1) - np.searchsorted(
        departures, first, side="right"
    )
    cap = int(active.max())
    openings = []
    for r, t in enumerate(first):
        base = max(first[r - 1] if r else 0, departures[r - cap] if r >= cap else 0)
        assert t >= base - 1e-7
        openings.append(max(0.0, t - base))
    shifted = 0
    for r, g in enumerate(groups):
        sessions = {}
        nodes = []
        for j in g:
            session = int(x[j, 14])
            prior = sessions.get(session)
            if prior is not None:
                assert ends[prior] <= starts[j] + 1e-6
            before = [k for k in nodes if ends[k] <= starts[j] + 1e-9]
            links = []
            if mode in ("chain", "near") and prior is not None:
                links = [prior]
            elif mode == "near" and before:
                links = [max(before, key=ends.__getitem__)]
            elif mode == "barrier" and before:
                # Maximal elements of the interval order. Every earlier
                # non-overlapping predecessor is represented transitively.
                cutoff = max(starts[k] for k in before)
                links = [
                    k for k in before if ends[k] > cutoff + 1e-9 or starts[k] >= cutoff
                ]
                assert links and max(ends[k] for k in links) == max(
                    ends[k] for k in before
                )
            if not links:
                seeds[r].append(j)
            for k in links:
                children[k].append(j)
            degree[j] = len(links)
            base = max((ends[k] for k in links), default=first[r])
            gap[j] = max(0.0, starts[j] - base)
            assert abs(starts[j] - gap[j] - base) < 1e-6
            sessions[session] = j
            shifted += int(prior is None and len(links) > 0)
            nodes.append(j)
        assert seeds[r] and seeds[r][0] == g[0]
    return Plan(roots, groups, seeds, children, degree, gap, openings, cap, shifted)
