"""Freeze the other rows in each observed PP step and test page shifts.
Use only complete, consecutive shapes with a final unaligned row.
Do not extrapolate cumulative step work to a pipeline wall-time speedup.
"""

import sys
import csv
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from pp_share_padding import (
    records,
    model,
    ceil,
    fits,
    timing,
    options,
    PAGE,
    QUANTUM,
    BUDGET,
)


def select(mode, c, p, w, other, remaining):
    if not other or w % QUANTUM or remaining <= w:
        return 0
    residual = remaining - w
    need = ceil(residual % QUANTUM)
    if mode != "all":
        if not need or need >= residual or need >= QUANTUM:
            return 0
        if mode in ("finish", "balanced", "drop") and (
            residual > BUDGET
            or c.chunk(p + w, residual, 0, 0.0, 0.0, BUDGET, 0) < residual
        ):
            return 0
    extra = next(options(c, p, w, other, remaining), 0)
    if mode == "all":
        return extra
    if extra < need:
        return 0
    if mode in ("balanced", "drop"):
        if timing(c, p, w + need, other) > timing(c, p + w, residual, []):
            return 0
        if (
            mode == "drop"
            and c.linear_ms[ceil(residual, QUANTUM)]
            <= c.linear_ms[ceil(residual - need, QUANTUM)]
        ):
            return 0
    return need


def plan(c, blocks, rows, j, mode):
    end = sum(blocks[max(blocks)])
    carry = 0
    stats = Counter()
    nxt = 0
    basepairs = newpairs = 0
    for i in sorted(blocks):
        if i == min(blocks):
            continue
        p, w = blocks[i]
        orig = p
        other = sorted((pi, wi, ji) for pi, wi, ji in rows[i] if ji != j)
        p = min(p + carry, end)
        old = timing(c, orig, w, other)
        remaining = end - p
        w2 = min(w, remaining)
        delta = 0
        if w2 == w and i < max(blocks):
            delta = select(mode, c, p, w2, other, remaining)
        w2 += delta
        carry += w2 - w
        assert carry >= 0 or i == max(blocks)
        basepairs += 2 * w * orig + w * w
        newpairs += 2 * w2 * p + w2 * w2
        new = timing(c, p, w2, other) if w2 or other else 0.0
        changed = w2 != w or (p != orig and w2 != 0)
        if changed:
            if (
                i < max(blocks)
                and w2
                and w2 < remaining
                and c.chunk(p, remaining, 0, 0.0, 0.0, BUDGET, 0) < w2
            ):
                stats["lower_cap"] += 1
            if new > max(old, c.target_ms) + 1e-6:
                stats["over"] += 1
            if (
                c.pairs(w2, p) + sum(c.pairs(wi, pi) for pi, wi, ji in other)
                > c.schedule[0]
            ):
                stats["unsafe"] += 1
            if w2 > 0 and other and not fits(c, p, w2, other, BUDGET):
                stats["join_risk"] += 1
        stats.update(
            changed_steps=int(changed),
            advances=int(delta > 0),
            advanced=delta,
            old_ms=old,
            new_ms=new,
            cut_steps=int(not w2 and not other),
            mixed_moves=int(delta > 0 and len(other) > 1),
        )
        stats["old_peak"] = max(stats["old_peak"], old)
        stats["new_peak"] = max(stats["new_peak"], new)
        nxt = p + w2
    assert basepairs == newpairs and carry == 0 and nxt == end
    return stats


def audit(n, r):
    b, rows, h = records(r)
    c = model(r)
    out = defaultdict(Counter)
    for j, blocks in h.items():
        if len(blocks) < 3 or len(blocks) != max(blocks) - min(blocks) + 1:
            continue
        if blocks[max(blocks)][1] % PAGE == 0:
            continue
        if not any(len(rows[i]) > 1 for i in blocks if min(blocks) < i < max(blocks)):
            continue
        if not all(
            blocks[i][0] == sum(blocks[i - 1]) for i in blocks if i > min(blocks)
        ):
            continue
        # Final mixed step may also be a first step for the next sequence.
        # First steps are never changed.
        for mode in ("all", "trim", "finish", "balanced", "drop"):
            a = plan(c, blocks, rows, j, mode)
            s = out[mode]
            s["available"] += 1
            if not a["advances"]:
                continue
            bad = any(a[k] for k in ("lower_cap", "over", "unsafe", "join_risk"))
            s["tried"] += 1
            s["at_risk"] += int(bad)
            for k in ("lower_cap", "over", "unsafe", "join_risk"):
                s["n_" + k] += int(a[k] > 0)
            if bad:
                continue
            s.update(a)
            s["better"] += int(a["old_ms"] > a["new_ms"] + 1e-5)
            s["slower"] += int(a["old_ms"] < a["new_ms"] - 1e-5)
            s["higher_peak"] += int(a["new_peak"] > a["old_peak"] + 1e-5)
    for mode, s in out.items():
        yield dict(
            run=n,
            variant=mode,
            **{
                k: round(s[k], 6)
                for k in "available tried at_risk n_lower_cap n_over n_unsafe n_join_risk advances advanced old_ms new_ms old_peak new_peak higher_peak cut_steps better slower".split()
            },
        )


if __name__ == "__main__":
    w = None
    for n in sys.argv[2:]:
        for row in audit(n, dict(np.load(Path(sys.argv[1]) / (n + ".rows.npz")))):
            if w is None:
                w = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                w.writeheader()
            w.writerow(row)
