"""Recover a unique row mapping using subsecond CRI timestamps.

Do not pool overlapping seconds. The same row label must have unanimous
support on every populated grid. Report the strongest individual grid.
Use only for one decoder on a single UTC day with exact execution times.
"""

from collections import defaultdict

import numpy as np
from stable30 import strength


def aligned(program, end_us, observations, minimum=5):
    program = np.asarray(program)
    end_us = np.asarray(end_us)
    observations = np.asarray(observations)
    if (
        program.ndim != 1
        or end_us.shape != program.shape
        or observations.ndim != 2
        or observations.shape[1] < 2
        or not np.isfinite(observations[:, :2]).all()
        or np.any(observations[:, :2] < 0)
        or np.any(observations[:, 0] >= 86400)
        or (np.diff(observations[:, 0]) < 0).any()
        or (np.diff(end_us) < 0).any()
        or not np.all(observations[:, 1] == observations[:, 1].astype(int))
        or minimum < 1
    ):
        raise ValueError("Expected ordered microsecond completions and CRI samples")
    candidates = defaultdict(dict)
    for shift in (0, 250000, 500000, 750000):
        logs = defaultdict(list)
        for sec, row in observations[:, :2]:
            logs[(round(sec * 1e6) + shift) // 1000000].append(int(row))
        for k, tally in strength(program, (end_us + shift) // 1000000, logs).items():
            for row, n in tally.items():
                candidates[k][row] = max(candidates[k].get(row, 0), n)
    return {
        k: next(iter(d))
        for k, d in candidates.items()
        if len(d) == 1 and max(d.values()) >= minimum
    }


def augment(old, supported):
    if any(k in supported and supported[k] != row for k, row in old.items()):
        raise ValueError("conflicting mapping")
    return {**old, **supported}
