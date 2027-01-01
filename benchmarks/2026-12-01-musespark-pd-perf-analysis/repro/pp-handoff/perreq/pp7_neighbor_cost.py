"""Advance / postpone one long granule while keeping adjacent PP rows fixed.

Only test observed, consecutive continuation rows. Preserve the two-step
query total including its attention pairs. This is an offline opportunity
screen. The following mixed rows are unavailable at scheduling time.
"""

from pathlib import Path
import sys
import csv
import numpy as np
from pp_share_padding import (
    records,
    model,
    fits,
    QUANTUM,
    BUDGET,
    timing,
)


def ends(rows, x, a, mask):
    result = {}
    times = {}
    for row, age in zip(x[mask], a[mask]):
        u, v = int(age[0]), int(age[1])
        first = set(j for p, w, j in rows[u] if p == row[9] + row[10])
        last = set(j for p, w, j in rows[v] if p + w == row[7])
        both = (first & last) - {0}
        assert len(both) == 1
        (j,) = both
        assert j not in result
        result[j] = int(row[7])
        times[j] = (u, v)
    return result, times


def critical(v, i, scales):
    # Keep the measured time not spent on the predecessor graph constant.
    delta = []
    prior = v[i, :, 3]
    for k, mul in enumerate(scales):
        host, start, done, prev = v[i + k].T
        first = host[0]
        wait0 = np.maximum(prev, np.r_[first, done[:-1]])
        lag = start - wait0
        assert (lag >= -1e-8).all()
        step = lag + (done - start) * mul
        cur = np.empty(8)
        for j in range(8):
            cur[j] = max(prior[j], first if j == 0 else cur[j - 1]) + step[j]
        delta.append(1000 * (cur[-1] - done[-1]))
        prior = cur
    return delta


def probe(n, base, table, path, geometry):
    r = dict(np.load(table / (n + ".rows.npz")))
    s = dict(np.load(base / (n + ".ext.npz")))
    z = dict(np.load(path / (n + ".edge.mass.npz")))
    v = np.load(geometry / (n + ".stages.npz"))["v"]
    x, a = s["x"], s["ages"]
    cost = model(r)
    b, rows, blocks = records(r)
    valid = z["valid"]
    final, times = ends(rows, x, a, valid)
    focus = valid & (a[:, 0] == a[:, 1]) & (x[:, 7] - x[:, 9] - x[:, 10] < 4096)

    def sumat(group):
        return np.bincount(a[group, 1].astype(int), z["total"][group], minlength=len(b))

    same = sumat(focus)
    total = sumat(valid)
    cells = []
    for j, seq in blocks.items():
        for i, (p, w) in seq.items():
            if i - 1 not in seq or i + 1 not in seq or b[i, 1] < 2:
                continue
            other = sorted((p1, w1, j1) for p1, w1, j1 in rows[i] if j1 != j)
            more = sorted((p1, w1, j1) for p1, w1, j1 in rows[i + 1] if j1 != j)
            pre, nxt = seq[i + 1]
            assert pre == p + w and sum(seq[i - 1]) == p and w % QUANTUM == 0
            assert abs(sum(critical(v, i, [1, 1]))) < 1e-5
            if j in final:
                end = final[j]
                assert end >= pre + nxt
            else:
                end = 0
            old = timing(cost, p, w, other)
            old2 = timing(cost, pre, nxt, more)
            for direction in (-1, 1):
                move = QUANTUM * direction
                nw = w + move
                after = nxt - move
                rec = dict(
                    step=i,
                    known=bool(end),
                    w=w,
                    nxt=nxt,
                    direction=direction,
                    eligible=False,
                    fit=False,
                    current=False,
                    only_next=not more,
                    finish=(end == pre + nxt),
                    already=float(same[i]),
                    now=float(total[i]),
                    later=float(total[i + 1]),
                    score=0.0,
                    delta=0.0,
                    next_delta=0.0,
                    peak=0.0,
                    worse=False,
                    next_locked=False,
                    first_move=0.0,
                    second_move=0.0,
                    joint=0.0,
                    pred=False,
                )
                if not end or nw < QUANTUM or after <= 0:
                    cells.append(rec)
                    continue
                assert nw + after == w + nxt and nw * (2 * p + nw) + after * (
                    2 * (p + nw) + after
                ) == w * (2 * p + w) + nxt * (2 * pre + nxt)
                rec["eligible"] = True

                def allows(start, size, peers, budget):
                    if size > cost.chunk(start, end - start, 0, 0.0, 0.0, budget, 0):
                        return False
                    return fits(cost, start, size, peers, budget)

                if not allows(p, nw, other, BUDGET):
                    cells.append(rec)
                    continue
                rec["current"] = True
                if not allows(p + nw, after, more, BUDGET):
                    cells.append(rec)
                    continue
                new = timing(cost, p, nw, other)
                new2 = timing(cost, p + nw, after, more)
                assert new > 0 and new2 > 0
                t, u = critical(v, i, [new / old, new2 / old2])
                # First shift for this row and second shift for all completing in i+1.
                # The weights are exposures, not counts of returned tokens.
                rec.update(
                    fit=True,
                    delta=new - old,
                    next_delta=new2 - old2,
                    peak=max(new, new2) - max(old, old2),
                    score=new + new2 - old - old2,
                    worse=new + new2 > old + old2 + 1.0e-5,
                    next_locked=allows(p + nw, after, more, int(b[i + 1, 9])),
                    first_move=t,
                    second_move=u,
                    joint=t * (total[i] > 0) + u * (total[i + 1] > 0),
                )
                if direction < 0:
                    before = cost.chunk(pre, end - pre, 0, 0.0, 0.0, BUDGET, 0)
                    extra = cost.chunk(p + nw, end - p - nw, 0, 0.0, 0.0, BUDGET, 0)
                    if extra >= before - move:
                        expected = timing(cost, pre, before, [])
                        predicted = timing(cost, p + nw, before - move, [])
                        rec["pred"] = (
                            max(new, predicted) < max(old, expected)
                            and new + predicted <= old + expected + 1.0e-5
                        )
                cells.append(rec)
    return cells


def summarize(n, data):
    for sign in (-1, 1):
        side = [z for z in data if z["direction"] == sign]
        groups = dict(
            all=side,
            charged=[z for z in side if z["already"] > 0],
            replace=[z for z in side if z["known"] and z["w"] >= 2 * QUANTUM],
            fit=[z for z in side if z["fit"]],
            fits_active=[z for z in side if z["fit"] and z["already"] > 0],
            shift=[z for z in side if z["fit"] and not z["worse"] and z["peak"] <= 0],
            no_mix=[z for z in side if z["fit"] and z["only_next"]],
            predict=[z for z in side if z["fit"] and z["pred"]],
        )
        for name, selected in groups.items():
            out = {
                k: round(sum(z[k] for z in selected), 5)
                for k in side[0]
                if k not in ("w", "step", "nxt", "direction")
            }
            yield dict(run=n, move=sign, group=name, n=len(selected), **out)


if __name__ == "__main__":
    roots = list(map(Path, sys.argv[1:5]))
    w = None
    for n in sys.argv[5:]:
        for row in summarize(n, probe(n, *roots)):
            if w is None:
                w = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                w.writeheader()
            w.writerow(row)
