"""Compare candidate D assignment signals at matched first admissions.

Only alternatives known to have booted but not yet started are counted.
Eligibility, constituent microbatches and storage barriers are not logged.
This test never assumes a reorder is legal, or predicts achieved throughput.
"""

import argparse
from pathlib import Path
import json
import numpy as np
from pp_prefill_demand import queue
from pp_signal import scores, by_rank_count


def opportunities(x, trim=60, margin=0.05):
    if min(trim, margin) < 0 or not np.isfinite([trim, margin]).all():
        raise ValueError("invalid span")
    # Treat simultaneous admissions as one ordered block. Exclude a possible co-launch.
    large = x[x[:, 6] > x[:, 3]]
    start = x[:, 1].min() + trim
    end = x[:, 5].max() - trim
    t = large[:, 6]
    both = np.zeros(len(large), dtype=bool)
    for r in (0, 1):
        q = large[large[:, 0] == r]
        # Count intervals [boot, start - margin) strictly spanning the decision.
        q = q[q[:, 6] - q[:, 3] > margin]
        waiting = by_rank_count(q, 3, t) - np.searchsorted(
            np.sort(q[:, 6]), t + margin, side="right"
        )
        both |= (large[:, 0] != r) & (waiting > 0)
    return large[both & (t >= start) & (t < end)]


def window(g, t, cap, age, relaxed=False):
    states = [queue(q, t, age) for q in g]
    seen = states[0][0] & states[1][0]
    ready = []
    needs = []
    for _, (run, _, tr, waiting) in states:
        needs.append(seen & (run < cap) & (tr > 0) & (waiting == 0))
        ready.append((waiting > 0) | ((run >= cap) & relaxed))
    return seen, (needs[0] & ready[1]).astype(int) - (needs[1] & ready[0]).astype(int)


def test_cases(x, g, cap, age, trim, margin, delays, relaxed=False):
    rows = opportunities(x, trim, margin)
    t = rows[:, 6]
    features = scores(x, t)
    chosen = 1 - 2 * rows[:, 0]
    out = {}
    for d in delays:
        seen, y = window(g, t + d, cap, age, relaxed)

        def counts(v):
            return [
                int(np.sum(v * y > 0)),
                int(np.sum(v * y < 0)),
                int(np.sum(seen & (v != 0))),
            ]

        a = dict(chosen=counts(chosen))
        for k, s in features.items():
            if k not in (
                "boot-unfinished",
                "fewer-checkpoints-16",
                "older-4",
                "fewer-checkpoints-8",
                "fewer-checkpoints-4",
                "net-wait-sec-5",
            ):
                continue
            # Only a decision in the opposite direction may be changed.
            a[k] = counts(np.where(s * chosen < 0, s, 0))
        out[d] = a
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, nargs="+")
    p.add_argument("--cap", type=int, default=4)
    p.add_argument("--age", type=float, default=0.5)
    p.add_argument("--margin", type=float, default=0.05)
    p.add_argument("--relaxed", action="store_true")
    a = p.parse_args()
    for path in a.source:
        z = np.load(path)
        out = test_cases(
            z["x"],
            [z["q0"], z["q1"]],
            a.cap,
            a.age,
            60,
            a.margin,
            [0, 1, 3, 5],
            a.relaxed,
        )
        print(path.name.split(".")[0], json.dumps(out))
