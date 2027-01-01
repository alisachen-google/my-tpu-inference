"""Fit no latency coefficients. Compare timestamped locked-Full and room intervals."""

import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

from pp_feedback_route import module, Config, replay
from pp_peer_carry import load
from pp_route_bracket import bounded_routes
from pp_room_phases import events


def ledger(ts, openings, ends, weights):
    assert np.all(openings <= ends)

    def column(t):
        ix = np.argsort(t, kind="stable")
        return np.r_[0, np.cumsum(weights[ix])][np.searchsorted(t[ix], ts, side="left")]

    return column(openings) - column(ends)


def calibrate(lib, n, data, folder, cri, logs, out):
    d, y, cap, _ = load(data, data, n)
    e = np.load(folder / (n + ".route.npy"))
    e[:, 4] = np.round(0.955 * e[:, 4])
    dyn, choices, scores = replay(lib, e, Config())
    use = e[:, -1] >= 0
    idx = e[use, -1].astype(int)
    values = np.zeros((len(idx), 2))
    values[idx] = (scores - dyn)[use]
    lookup = bounded_routes(
        Path("perreq", n + ".jsonl"), logs / n / "router.log", include_time=True
    )
    times = {t * 1e6: rec for t, rec in lookup.items()}
    assert len(times) == len(lookup)
    by_room = events(cri / (n + ".cri"))
    raw = np.array([row[:6] for row in d["rows"]])
    stamps = np.array(d["routes"])[:, 1]
    side = np.array(d["routes"])[:, 0].astype(int)
    marks = []
    for i, start in enumerate(y["start"]):
        entry = times[start]
        assert abs(stamps[i] - entry["decision_ns"] / 1e3) < 0.5
        r = by_room[str(entry["room"])]
        row = []
        for k in ("store_offer", "bootstrap", "admit"):
            if r.get(k):
                assert int(r[k][2]["prompt"]) in (
                    raw[i, 3],
                    int((raw[i, 3] - 1) // 256 * 256),
                )
                row.append(r[k][0] * 1e6)
            else:
                row.append(np.nan)
        marks.append(row)
    obs = np.asarray(marks)
    placed = np.where(np.isnan(obs[:, 0]), raw[:, 0], obs[:, 0])
    a = np.clip(placed, y["start"], raw[:, 1])
    q = np.loadtxt(cri / (n + ".qq"), dtype=np.int64)

    def compare(tag, x, y):
        err = np.abs(x - y)
        return [
            tag,
            len(err),
            round(float(np.corrcoef(x, y)[0, 1]), 3),
            round(float(np.median(err)) / 1e3, 1),
            round(float(np.quantile(err, 0.9)) / 1e3, 1),
        ]

    tests = defaultdict(list)
    for k in (0, 1):
        v = q[q[:, 0] == k]
        t = v[:, 1]
        j = np.searchsorted(t, stamps, "left") - 1
        ok = (j >= 0) & (stamps - t[j] <= 5e5)
        totals = v[:, 3] + 16384 * v[:, 2]
        tests["hold"].append(np.column_stack((totals[j[ok]], values[ok, k])))
        ix = np.flatnonzero(side == k)
        s, f, b, p, o, h = raw[ix].T
        for name, start in (
            ("arrive", y["start"][ix]),
            ("store", a[ix]),
            ("rounded", s),
            ("first", f),
        ):
            cooked = ledger(t, start, b, p) + 16384 * ledger(
                t, np.minimum(f, b), b, np.ones(len(ix))
            )
            mask = (t >= min(stamps)) & (t < max(stamps))
            tests[name].append(np.column_stack((cooked[mask], totals[mask])))
    # Epoch ms here, matching the router log. Keep the request data private.
    assert np.isfinite(obs[:, 0]).all()
    np.save(
        out / (n + ".holds.npy"),
        np.column_stack((a / 1e3, raw[:, 1] / 1e3, raw[:, 2] / 1e3, raw[:, 3])),
    )
    np.savez(out / (n + ".active.npz"), marks=obs, admit=a, score=values)
    return [
        n,
        len(idx),
        np.isnan(obs[:, 0]).sum(),
        int((placed < stamps).sum()),
        int((placed > raw[:, 1]).sum()),
        *[compare(k, *np.concatenate(v).T) for k, v in tests.items()],
    ]


if __name__ == "__main__":
    data, folder, cri, logs, out = map(Path, sys.argv[1:6])
    lib = module(folder / "base.py")
    for n in sys.argv[6:]:
        print(*calibrate(lib, n, data, folder, cri, logs, out), flush=True)
