"""Bracket a historical D handoff without claiming ready timestamps from PP7.

All dependency edges are tied to the unmodified observation. This approach
does not reconstruct the runtime scheduler or support decoder remapping.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class Gates:
    after: list
    children: list
    turn: list
    reclaim: list


def construct(x, side, cap, band=0.1, slack=0.05, share=1.0, strict=True):
    assert 0 <= share <= 1 and band >= 0 and slack >= 0
    count = len(x)
    children = [[] for _ in range(count)]
    parent = [-1] * count
    reclaim = np.zeros(count)
    turn = np.zeros(count)
    lengths = x[:, 4] - x[:, 3]
    for d in np.unique(side):
        active = np.flatnonzero((side == d) & (lengths > 0))
        # For each active request, assign the most recently released slot
        # when the observed row count rebounds from cap-1 to cap.
        free = [(-np.inf, -1)] * cap
        for j in active[np.argsort(x[active, 3], kind="stable")]:
            first = x[j, 3]
            choices = [(e, i, k) for k, (e, i) in enumerate(free) if e <= first + 1e-8]
            assert choices, (d, j, first)
            e, i, k = max(choices)
            if i >= 0 and len(choices) == 1 and first - e <= band:
                since = x[j, 10] if x[j, 11] == 1 else (np.inf if strict else x[j, 2])
                at = max(since, x[j, 2], x[j, 1]) + slack
                take = share * max(0.0, first - at)
                if take > 0:
                    assert x[i, 3] < first and side[i] == side[j]
                    assert not children[i]
                    children[i].append(int(j))
                    parent[j] = int(i)
                    reclaim[j] = take
                    turn[j] = max(0.0, first - e)
            free[k] = (x[j, 4], int(j))
    assert sum(len(v) for v in children) == int(np.count_nonzero(reclaim))
    return Gates(parent, children, turn.tolist(), reclaim.tolist())
