"""Compare length signals with cutoffs learned on the opposite decoder."""

from pathlib import Path
import sys
import numpy as np
from stable30 import routed
from pp_fifth_exposure import onsets
from pp_row_margin import changes
from stable30 import boundaries


def episodes(groups, zero, data, cap, cycles):
    chunks = []
    checks = []
    for rank, turns in sorted(groups.items()):
        x = data[data[:, 0] == rank]
        _, _, _, left, right, last, mx, tie, entry = onsets(turns, zero, x)
        assert not np.any(tie)
        q = cycles[rank]
        assert len(q) > 0 and np.all(np.diff(q[:, 0]) >= 0)
        # Use the nearest *preceding* snapshot, never a future queue.
        use = x[:, 2] == cap
        split = np.r_[
            True,
            (right[:-1] != left[1:])
            | (np.diff(entry) != 0)
            | (np.diff(x[:, 2]) != 0)
            | (np.diff(x[:, 3]) != 0)
            | np.any(np.diff(x[:, 8:], axis=0) != 0, axis=1),
        ]
        head = np.flatnonzero(split)
        ends = np.r_[head[1:], len(x)]
        idx = np.searchsorted(q[:, 0], x[head, 1], side="right") - 1
        good = (idx >= 0) & (x[head, 1] - q[idx, 0] <= 0.5)
        for i, j, k, fresh in zip(head, ends, idx, good, strict=True):
            if not use[i] or j - i < 8:
                continue
            batch = x[i:j]
            assert np.all(batch[:, 3] == batch[0, 3])
            med = np.median(batch[:, 4:8], axis=0)
            chunks.append(
                (
                    rank,
                    x[i, 1],
                    batch[0, 3],
                    last[i],
                    mx[i],
                    *med,
                    len(batch),
                    batch[:, 4].sum(),
                    q[k, 3] if fresh else -1,
                )
            )
        pts = changes(x, *boundaries(turns, zero), 8, 0.5)
        checks.extend((rank, *row) for row in pts if row[0] == cap)
    return np.array(chunks), np.array(checks)


def slopes(data, n):
    # Hold out a complete worker. Equal-width bins weight each measured cycle equally.
    x = data[(data[:, 2] == n)]
    vals = []
    for k in np.unique(x[:, 3] // 131072):
        z = x[x[:, 3] // 131072 == k]
        if len(z) >= 100:
            vals.append((z[:, 3].mean() / 1e6, np.median(z[:, 4]), len(z)))
    assert len(vals) >= 3
    a, b, w = np.array(vals).T
    slope, base = np.polyfit(a, b, 1, w=np.sqrt(w))
    assert slope > 0 and base > 0
    return np.array([base, slope, min(a), max(a)])


def predict(f, x):
    return f[0] + f[1] * x / 1e6


def within(f, x):
    return (x >= f[2] * 1e6) & (x <= f[3] * 1e6)


def evaluate(episodes, checks, cycles, cap):
    errors = []
    params = []
    for d in (0, 1):
        test = episodes[episodes[:, 0] == d]
        train = episodes[episodes[:, 0] != d]
        sub = cycles[cycles[:, 0] != d]
        model = slopes(sub, cap)
        ref = slopes(sub, cap - 1)
        params.append([*model, *ref])
        late = np.quantile(train[:, 5], 0.9)
        for q in (0.1, 0.2, 0.3):
            for name, score in [
                ("last", lambda a: a[:, 3]),
                ("max", lambda a: a[:, 4]),
                ("before", lambda a: a[:, 2] - a[:, 3]),
                ("total", lambda a: a[:, 2]),
            ]:
                cutoff = np.quantile(score(train), 1 - q)
                select = score(test) > cutoff
                slow = test[:, 5] > late
                errors.append(
                    (
                        d,
                        q,
                        name,
                        int(cutoff),
                        len(test),
                        select.sum(),
                        slow.sum(),
                        (select & slow).sum(),
                        test[select, 5].sum(),
                    )
                )
        e = predict(model, test[:, 2]) - test[:, 5]
        z = within(model, test[:, 2])
        ref4 = predict(ref, test[:, 2] - test[:, 3])
        ok = z & within(ref, test[:, 2] - test[:, 3])
        m = (cap * ref4 / ((cap - 1) * test[:, 5]) - 1) * 100
        print(
            "holdout",
            d,
            len(test),
            z.sum(),
            "med_abs_ms",
            round(np.median(abs(e[z])), 4),
            "comparable",
            ok.sum(),
            "negative",
            (m[ok] <= 0).sum(),
            "gain_median",
            round(np.median(m[ok]), 2),
            "threshold",
            round(late, 3),
        )
    for q in (0.1, 0.2, 0.3):
        for name in ("last", "max", "before", "total"):
            values = [x[3:] for x in errors if x[1] == q and x[2] == name]
            _, count, pred, true, both, ms = np.sum(values, axis=0)
            print(
                q,
                name,
                [x[0] for x in values],
                int(pred),
                int(true),
                int(both),
                *[round(100 * v, 2) for v in (pred / count, both / true, both / pred)],
                round(ms / pred, 2),
            )
    print(
        "paired",
        len(checks),
        int(np.sum(checks[:, -2] <= 0)),
        "median",
        np.round(np.median(checks[:, [-2, -1]], axis=0), 2),
    )
    for label, sel in [
        ("negative", checks[:, -2] <= 0),
        ("positive", checks[:, -2] > 0),
    ]:
        if sel.sum():
            print(
                label,
                int(sel.sum()),
                round(np.median(checks[sel, 3])),
                np.round(np.median(checks[sel][:, [5, 9, -2, -1]], axis=0), 3),
            )
    print(
        "supported",
        len(episodes),
        "windows of at least 8 consecutive cycles",
        int(episodes[:, 9].sum()),
        "cycles",
    )
    for s in [
        np.ones(len(episodes), bool),
        episodes[:, 5] > np.quantile(episodes[:, 5], 0.9),
    ]:
        have = s & (episodes[:, -1] >= 0)
        print(
            "queue",
            s.sum(),
            have.sum(),
            *[round(np.mean(episodes[have, -1] >= i), 3) for i in [1, 2, 3]],
        )
    return np.array(params)


def held_out(episodes, block=60, seed=3172, trials=4000):
    """Resample joint wall-time blocks, conditional on two cross-fitted thresholds."""
    if not len(episodes) or set(np.unique(episodes[:, 0])) != {0, 1} or block <= 0:
        raise ValueError("Require two devices and positive block length")
    bucket = ((episodes[:, 1] - episodes[:, 1].min()) // block).astype(int)
    nb = 1 + bucket.max()
    a = np.zeros((nb, 3), dtype=int)
    for rank in [0, 1]:
        sel = episodes[:, 0] == rank
        train = episodes[~sel]
        test = episodes[sel]
        slow = test[:, 5] > np.quantile(train[:, 5], 0.9)
        use = slow & (test[:, 2] > np.quantile(train[:, 2], 0.9))
        last = slow & (test[:, 3] > np.quantile(train[:, 3], 0.9))
        np.add.at(a, bucket[sel], np.c_[slow, use, last].astype(int))
    if a[:, 0].sum() == 0:
        raise ValueError("No positive slow events")
    rng = np.random.default_rng(seed)
    z = rng.multinomial(nb, np.full(nb, 1.0 / nb), size=trials) @ a
    z = z[z[:, 0] > 0]
    delta = (z[:, 1] - z[:, 2]) / z[:, 0]
    y = a.sum(axis=0)
    return (
        nb,
        y,
        100 * np.array([(y[1] - y[2]) / y[0], *np.quantile(delta, [0.025, 0.975])]),
    )


def main():
    routes, stable, clocks, out = map(Path, sys.argv[1:5])
    for name in sys.argv[5:]:
        groups, zero = routed(name, routes, timed_routes=True)
        data = np.load(stable / (name + ".stable.npy"), allow_pickle=False)
        q = {
            rank: np.load(
                clocks
                / (
                    name
                    + (".decode" if rank == 0 else f".decode{rank + 1}")
                    + ".queue87.npy"
                ),
                allow_pickle=False,
            )
            for rank in groups
        }
        cap = int(max(data[:, 2]))
        print(name, cap)
        episodes_, checks = episodes(groups, zero, data, cap, q)
        for seconds in (30, 60, 120):
            nb, y, ci = held_out(episodes_, seconds)
            print("blocked", seconds, nb, y, ci.round(2))
        params = evaluate(episodes_, checks, data, cap)
        np.savez(
            out / (name + ".windows.npz"),
            episodes=episodes_,
            checks=checks,
            models=params,
        )


if __name__ == "__main__":
    main()
