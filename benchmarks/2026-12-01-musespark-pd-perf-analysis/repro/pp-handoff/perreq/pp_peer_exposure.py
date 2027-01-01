"""Where do the extra D pages intersect an observed vacancy?
Tie per-D queue, client, PP stages and read-only prefix probes. Do not add the
result across overlapping cohorts. No counterfactual transfer time is assumed.
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from pp7_stage_work import integrate
from pp_peer_screen import candidates
from pp_prefill_demand import cover
from pp_result_wait import weights


def join(y, raw, x):
    idx = defaultdict(list)
    for i, r in enumerate(x):
        idx[int(round(r[1] * 1000))].append(i)
    seen = set()
    mapping = np.full(len(y["p"]), -1, dtype=int)
    for i, (row, route) in enumerate(zip(raw["rows"], raw["routes"], strict=True)):
        rank, now = route[:2]
        p = row[3]
        ft = row[1] / 1e6
        matches = [
            j
            for j in idx[round(now * 0.001)]
            if rank == x[j, 0] and p == x[j, 7] and abs(x[j, 5] - ft) < 1.0e-4
        ]
        if matches:
            assert len(matches) == 1
            j = matches[0]
            assert j not in seen and row[5] * 256 == x[j, 11]
            seen.add(j)
            mapping[i] = j
    return mapping


def breakdown(z, valid, cycles):
    x, a = z["x"], z["ages"]
    g = [z["q0"], z["q1"]]
    (cap,) = {q[:, 1].max() for q in g}
    day = x[:, 1].min() // 86400 * 86400
    lo = x[:, 1].min() + 60
    hi = x[:, 5].max() - 60
    cost = np.zeros((len(x), 3))
    ledger = np.zeros(4)
    for rank, c in enumerate(cycles):
        idx = valid & (x[:, 0] == rank)
        st = c[:, 0] + day
        assert st[0] < lo < hi < st[-1]
        first = a[idx, 2]
        last = a[idx, 5]
        ft = x[idx, 5]
        boot = x[idx, 3]
        enter = st[1:][(c[:-1, 3] > c[:-1, 2]) & (c[:-1, 1] < 50)]
        end = np.minimum(ft, np.r_[enter, np.inf][np.searchsorted(enter, last)])
        times = np.unique(
            np.r_[
                lo,
                hi,
                st,
                first,
                last,
                end,
                boot,
                *[q[:, 0] + off for q in g for off in (-0.5, 0.0, 0.5)],
            ]
        )
        times = times[(times >= lo) & (times <= hi)]
        dt = np.diff(times)
        t = times[:-1] + dt * 0.5
        valid0, under, both, pair = weights(g, t, 0.5, cap)
        j = np.searchsorted(st, t, side="right") - 1
        local = (cap - np.maximum(c[j, 2], c[j, 3])) * (c[j, 1] <= 50)
        remain = np.minimum(local, pair[rank] * both)
        ledger[0] += dt @ remain
        for k, (left, right) in enumerate(((last, end), (first, last), (boot, first))):
            active = cover(left, right, t)
            n = np.minimum(active, remain)
            w = n / np.maximum(active, 1)
            cost[idx, k] = integrate({0: (left, right)}, times, w)[0]
            assert abs(dt @ n - cost[idx, k].sum()) < 1e-5
            remain = remain - n
            ledger[1 + k] += dt @ n
    assert ledger[0] >= sum(ledger[1:]) - 1e-6
    return cost, ledger


def one(n, folder, decisions, clocks, edges, devices):
    d = json.loads((folder / (n + ".both")).read_bytes())
    y = dict(np.load(decisions / (n + ".gate.npz")))
    z = dict(np.load(clocks / (n + ".ext.npz")))
    valid = np.load(edges / (n + ".edge.mass.npz"))["valid"]
    x = z["x"]
    a = z["ages"]
    cc = [
        np.load(devices / (n + "." + key + ".cycle86.npy"))
        for key in ("decode", "decode2")
    ]
    rel = join(y, d, x)
    mask = (rel >= 0) & valid[rel]
    timing, totals = breakdown(z, valid, cc)
    tests = dict(candidates(y))
    tests.update(
        total=np.ones(len(rel), bool), moved_lost=(y["policy"] == 1) & (y["edge"] > 0)
    )
    for key in (
        "total",
        "moved",
        "moved_lost",
        "kept_large",
        "price145",
        "increment",
        "ratio130",
    ):
        ids = tests[key] & mask & y["ok"]
        j = rel[ids]
        # Intersect only actual P prefix lengths with the prefix beyond
        # the recorded D hold. A FULL-only probe does not include the tail.
        held = np.ceil(x[j, 7] / 256) * 256 - x[j, 11]
        assert np.all(held == a[j, 7])
        p = x[j, 7] - x[j, 8]
        extra = np.minimum(np.maximum(0, y["edge"][ids] * 256), x[j, 11])
        if key == "kept_large":
            extra = np.minimum(np.maximum(0, -y["edge"][ids] * 256), x[j, 11])
        if key == "total":
            extra = np.where(y["policy"][ids] == 1, extra, 0)
        overlap = np.maximum(0.0, np.minimum(p - held, extra))
        sub = timing[j]
        yield dict(
            run=n,
            group=key,
            n=int(tests[key].sum()),
            matched=int(ids.sum()),
            d_rx=x[j, 11].sum(),
            opportunity=extra.sum(),
            p_seen=overlap.sum(),
            unmatched_p=(extra - overlap).sum(),
            detail_ok=(x[j, 9] + x[j, 10] == p).sum(),
            detail_extra=extra[x[j, 9] + x[j, 10] == p].sum(),
            detail_overlap=overlap[x[j, 9] + x[j, 10] == p].sum(),
            dev_overlap=np.maximum(0.0, np.minimum(x[j, 9] - held, extra))[
                x[j, 9] + x[j, 10] == p
            ].sum(),
            recall=(a[j, 8] > 0).sum(),
            after=sub[:, 0].sum(),
            during=sub[:, 1].sum(),
            early=sub[:, 2].sum(),
            affected=(sub.sum(axis=1) > 1e-6).sum(),
            measured_empty=totals[0],
            pool_after=totals[1],
            pool_during=totals[2],
            pool_early=totals[3],
        )


if __name__ == "__main__":
    writer = None
    for n in sys.argv[6:]:
        for row in one(n, *map(Path, sys.argv[1:6])):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(
                {k: v if isinstance(v, str) else round(v, 7) for k, v in row.items()}
            )
