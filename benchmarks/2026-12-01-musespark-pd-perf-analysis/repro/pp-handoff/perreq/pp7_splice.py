"""Ablate one granularity limit on short, contiguous single-row PP chains.

Measured service on all stages, preserve handoff lags plus the 12-outstanding
limit. Do not count the sum of overlapping replays as elapsed time. The full
replay changes only the block boundary. No interleaving, feedback, KV state,
client demand or generated tokens are resimulated.
"""

import csv
import sys
from pathlib import Path
import numpy as np
from pp7_neighbor_cost import ends
from pp7_urgent import issue, costs
from pp_query_groups import features, blocks
from pp_share_padding import BUDGET, model, records, QUANTUM


def replay(c, changes, first, stop, anchor):
    host, done, duration, lag = c
    prev = list(done[first - 12 : first])
    out = []
    i = first
    while i < stop:
        k, run = changes.get(i, (i, duration[i]))
        lower = done[i, 0] - duration[i, 0] - lag[i, 0] if anchor else -np.inf
        t = issue(prev, lag[i], run, lower)
        out.append((k, t - done[k, -1]))
        i = k + 1
    return np.asarray(out)


def cases(r, z, mass, clock):
    b, rows, _ = records(r)
    x, a = z["x"], z["ages"]
    mask = mass["valid"]
    end, pairs = ends(rows, x, a, mask)
    keys = {
        tuple(map(int, u[:2])): t for t, u in enumerate(a) if mask[t] and u[1] > u[0]
    }
    price = model(r)
    f = features(b, r["rows"], r["ladder"], float(r["slope"]))
    host, done, duration, lag = clock
    valid = []
    for j, L in end.items():
        i, k = pairs[j]
        if i == k:
            continue
        p, w = next((q, t) for q, t, s in rows[i] if s == j)
        n = L - p
        if n >= QUANTUM * 4:
            continue
        label = "mixed"
        candidate = all(
            len(rows[u]) == 1 and rows[u][0][2] == j for u in range(i, k + 1)
        )
        if candidate:
            assert all(
                rows[u][0][0] + rows[u][0][1] == rows[u + 1][0][0] for u in range(i, k)
            )
            assert sum(rows[u][0][1] for u in range(i, k + 1)) == n
            if price.chunk(p, n, 0, 0.0, 0.0, BUDGET, 0) < n:
                label = "hard"
            elif i < 12 or k + 24 >= len(b):
                label = "border"
            else:
                label = "ok"
        record = dict(start=i, tail=k, tokens=n, prefix=p, first=w, group=label)
        if label != "ok":
            valid.append((record, None))
            continue
        row = keys[(i, k)]
        assert x[row, 7] == L and x[row, 9] + x[row, 10] == p
        before = f["grouped"][i : k + 1]
        fixed = r["ladder"][(n - 1) // QUANTUM]
        after = float(fixed + r["slope"] * blocks(p, n)[1])
        summed = duration[i : k + 1].sum(0)
        run = summed * (after / before.sum())
        prev = done[i - 1]
        # Observed before this host launch or known to be in flight.
        overlap = prev > host[i, 0]
        live = int(np.sum(done[i - 12 : i, 7] > host[i, 0]))
        lead = float(max(0, prev[-1] - host[i, 0]))
        local = after * len(prev) - before.sum() - (len(prev) - 1) * max(before)
        record.update(
            depth=live,
            busy=int(overlap.sum()),
            prior_ms=lead * 1000,
            queued=int(b[i, 5]),
            pressure=mass["total"][row],
            gap=mass["busy"][row],
            first_ms=before[0],
            merged_ms=after,
            isolated_ms=local,
            change_ms=(run[0] - summed[0]) * 1000,
            peak_old=max(before),
            new_query=n - w,
        )
        for key, anchor in [("free", False), ("bound", True)]:
            v = replay(clock, {i: (k, run)}, i, k + 25, anchor)
            assert len(v) == 25
            if (i % 100) == 0:
                check = replay(clock, {}, i, k + 25, anchor)
                assert np.max(np.abs(check[:, 1])) < 1e-6
            record.update({key + "%d" % u: v[u, 1] * 1000 for u in (0, 1, 4, 12, 24)})
        valid.append((record, run))
    return valid


def study(n, base, table, mass, shape, out):
    z = dict(np.load(base / (n + ".ext.npz")))
    r = dict(np.load(table / (n + ".rows.npz")))
    m = dict(np.load(mass / (n + ".edge.mass.npz")))
    v = np.load(shape / (n + ".stages.npz"))["v"]
    c = costs(v)
    tests = cases(r, z, m, c)
    valid = [(row, run) for row, run in tests if row["group"] == "ok"]
    with (out / (n + ".splice.csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(valid[0][0]))
        w.writeheader()
        w.writerows(row for row, run in tests)
    b = r["x"]
    a = z["ages"]
    idx = a[m["valid"], 1].astype(int)
    cnt = np.bincount(idx, minlength=len(b))
    mass_steps = np.bincount(idx, weights=m["total"][m["valid"]], minlength=len(b))
    for tag, fn in [
        ("control", lambda row: False),
        ("all", lambda row: True),
        ("isolated", lambda row: row["isolated_ms"] < 0),
        ("live", lambda row: row["depth"] > 0),
        ("many", lambda row: row["depth"] >= 4),
        ("deep", lambda row: row["depth"] >= 8),
        ("busy", lambda row: row["queued"] > 0),
        ("tiny", lambda row: row["prefix"] < 32768 and row["tokens"] <= 1280),
    ]:
        changes = {row["start"]: (row["tail"], run) for row, run in valid if fn(row)}
        for anchor in (False, True):
            result = replay(c, changes, 12, len(b), anchor)
            t = result[:, 0].astype(int)
            assert cnt[t].sum() == cnt[12:].sum()
            delta = result[:, 1]
            if not changes:
                assert np.max(np.abs(delta)) < 1e-6
            yield dict(
                run=n,
                tag=tag,
                anchor=int(anchor),
                count=len(changes),
                removed=len(b) - 12 - len(t),
                tail_s=round(delta[-1], 6),
                n=int(cnt[t].sum()),
                terminal_s=round(np.dot(cnt[t], delta), 5),
                last=round(np.quantile(delta, 0.90), 6),
                later=int(cnt[t[delta > 1e-6]].sum()),
                mass_later=round(mass_steps[t[delta > 1e-6]].sum(), 6),
                mass_earlier=round(mass_steps[t[delta < -1e-6]].sum(), 6),
            )


if __name__ == "__main__":
    roots = list(map(Path, sys.argv[1:6]))
    w = None
    for n in sys.argv[6:]:
        for row in study(n, *roots):
            if w is None:
                w = csv.DictWriter(sys.stdout, fieldnames=list(row))
                w.writeheader()
            w.writerow(row)
