"""Page-aligned shrinkage on paired continuation passes. Account for the
new prefix in the next step and bound selection without future queue data.
"""

from pathlib import Path
import sys
import csv
import numpy as np
from pp7_neighbor_cost import ends, critical
from pp_share_padding import records, model, fits, timing, QUANTUM, BUDGET, ceil


def shrink(c, p, w, peers, remaining):
    # Smallest page multiple that removes an entire query bucket.
    used = w + sum(n for prefix, n, tag in peers)
    delta = ceil(used % QUANTUM)
    if not 0 < delta < QUANTUM or w - delta < QUANTUM:
        return 0, False
    assert ceil(used, QUANTUM) - ceil(used - delta, QUANTUM) == QUANTUM
    r = remaining - w
    old = timing(c, p, w, peers)
    new = timing(c, p, w - delta, peers)
    # Predict using an unshared final chunk. The next step limit is not known.
    offer = (
        r > 0
        and r + delta <= BUDGET
        and ceil(r, QUANTUM) == ceil(r + delta, QUANTUM)
        and r + delta <= c.chunk(p + w - delta, r + delta, 0, 0.0, 0.0, BUDGET, 0)
    )
    if offer:
        original = timing(c, p + w, r, [])
        stretched = timing(c, p + w - delta, r + delta, [])
        offer = (
            max(original, old) >= max(new, stretched)
            and new + stretched < old + original
            and stretched <= c.target_ms
        )
    return delta, offer


def audit(n, base, table, path, geometry):
    r = dict(np.load(table / (n + ".rows.npz")))
    s = dict(np.load(base / (n + ".ext.npz")))
    z = dict(np.load(path / (n + ".edge.mass.npz")))
    v = np.load(geometry / (n + ".stages.npz"))["v"]
    x, a = s["x"], s["ages"]
    cost = model(r)
    b, rows, blocks = records(r)
    valid = z["valid"]
    final, _ = ends(rows, x, a, valid)
    focus = valid & (a[:, 0] == a[:, 1]) & (x[:, 7] - x[:, 9] - x[:, 10] < 4096)
    same = np.bincount(a[focus, 1].astype(int), z["total"][focus], minlength=len(b))
    cells = []
    for j, seq in blocks.items():
        if j not in final:
            continue
        end = final[j]
        for i, (p, w) in seq.items():
            if i - 1 not in seq or i + 1 not in seq or b[i, 1] < 2:
                continue
            peers = sorted((pi, wi, ji) for pi, wi, ji in rows[i] if ji != j)
            more = sorted((pi, wi, ji) for pi, wi, ji in rows[i + 1] if ji != j)
            pre, nxt = seq[i + 1]
            assert pre == p + w and sum(seq[i - 1]) == p and w % QUANTUM == 0
            delta, activate = shrink(cost, p, w, peers, end - p)
            if not delta:
                continue
            new_w = w - delta
            new_n = nxt + delta
            assert new_w * (2 * p + new_w) + new_n * (2 * (p + new_w) + new_n) == w * (
                2 * p + w
            ) + nxt * (2 * pre + nxt)
            rec = dict(
                delta=delta,
                activate=activate,
                final=end == pre + nxt,
                same=float(same[i]),
                applies=False,
                free=False,
                improves=False,
                over=False,
                reduced=0.0,
                next_extra=0.0,
                change=0.0,
                peak=0.0,
                joint=0.0,
                first_ms=0.0,
                next_ms=0.0,
            )
            cells.append(rec)
            if new_n > cost.chunk(
                pre - delta, end - pre + delta, 0, 0.0, 0.0, BUDGET, 0
            ) or not fits(cost, pre - delta, new_n, more, BUDGET):
                continue
            if not fits(cost, p, new_w, peers, BUDGET):
                continue
            old = timing(cost, p, w, peers)
            old2 = timing(cost, pre, nxt, more)
            new = timing(cost, p, new_w, peers)
            new2 = timing(cost, pre - delta, new_n, more)
            peak = max(new, new2) - max(old, old2)
            change = new + new2 - old - old2
            move1, move2 = critical(v, i, [new / old, new2 / old2])
            rec.update(
                applies=True,
                free=ceil(int(b[i + 1, 2] + delta), QUANTUM) == b[i + 1, 9],
                improves=peak <= 1e-6 and change < 0,
                over=new2 > cost.target_ms,
                reduced=old - new,
                next_extra=new2 - old2,
                change=change,
                peak=peak,
                joint=move1 + move2,
                first_ms=move1,
                next_ms=move2,
            )
    for label, take in (
        ("all", lambda q: True),
        ("end", lambda q: q["final"]),
        ("all_fit", lambda q: q["applies"]),
        ("spare", lambda q: q["free"]),
        ("oracle", lambda q: q["improves"]),
        ("online", lambda q: q["activate"]),
        ("safe", lambda q: q["activate"] and q["improves"]),
    ):
        subset = [z for z in cells if take(z)]
        yield dict(
            run=n,
            group=label,
            n=len(subset),
            **{k: round(float(sum(z[k] for z in subset)), 6) for k in cells[0]},
        )


if __name__ == "__main__":
    roots = list(map(Path, sys.argv[1:5]))
    w = None
    for n in sys.argv[5:]:
        for row in audit(n, *roots):
            if w is None:
                w = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                w.writeheader()
            w.writerow(row)
