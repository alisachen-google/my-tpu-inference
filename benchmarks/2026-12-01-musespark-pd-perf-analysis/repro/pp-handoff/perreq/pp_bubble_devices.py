"""Intersect each PP state with program unions, in UTC microseconds.

Run from the private directory containing perreq/ and stall/. Cache contains
private intervals only. No per-request fields are exported.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from pp_prefill_demand import cover
from pp_busy_ranks import edges, parse, union
from pp_credit_exposure import events


def cache(n, path):
    lo, hi = edges(n)
    if not path.is_file():
        data, _ = parse(n, lo, hi)
        assert len(data) == 24
        a = {}
        for (role, rank), d in sorted(data.items()):
            groups = {
                g: np.frombuffer(b, dtype=np.int64).reshape(-1, 2) for g, b in d.items()
            }
            for key, names in [
                ("busy", list(groups)),
                ("forward", ["target", "draft", "other_forward"]),
                ("target", ["target"]),
            ]:
                intervals = union(
                    np.concatenate([groups[g] for g in names if g in groups])
                )
                a[f"{role}_{rank}_{key}"] = intervals
        np.savez(path, lo=lo, hi=hi, **a)
    z = np.load(path)
    assert lo == z["lo"] and hi == z["hi"]
    return z, lo, hi


def intersect(intervals, grid):
    x, y = intervals.T
    # Integral of the indicator of nonoverlapping program intervals.
    left = np.searchsorted(y, grid, side="right")
    area = np.r_[0, np.cumsum(y - x)][left]
    area += np.maximum(0, grid - np.r_[x, grid[-1]][left])
    inc = np.diff(area)
    assert (inc >= 0).all() and np.all(inc <= np.diff(grid))
    return inc


def analyze(n, args):
    z, lo, hi = cache(n, args.cache / (n + ".intervals.npz"))
    v = np.load(args.stages / (n + ".stages.npz"))["v"]
    data = np.load(args.stages / "strict" / (n + ".ext.npz"))
    r = np.load(args.rows / (n + ".rows.npz"))
    valid = np.load(args.mass / (n + ".edge.mass.npz"))["valid"]
    day = lo // 86400000000 * 86400
    known, boot, *_ = events(v, data["x"], data["ages"], r, valid, day)
    offset = lo - day * 1000000

    def us(y):
        return np.rint(y * 1e6).astype(np.int64) - offset

    h, s, e, p = us(v).transpose(2, 0, 1)
    a, b = p[12, 0], e[-13, 0]
    assert 0 <= a < b <= hi - lo
    release = us(np.maximum(v[:, :, 3][:, 0], boot))
    clients = np.load(args.clients / (n + ".clients.npy"))
    first = us(clients[:, 3] - day)
    last = np.maximum(first, us(clients[:, 4] - day))
    tiny = clients[:, 4] - clients[:, 3] <= 1e-6
    assert np.all(clients[tiny, 8] <= 0) and np.all(clients[tiny, 9] <= 2)
    last[tiny] = first[tiny]
    horizon = 300 * 1000000
    grid = np.unique(
        np.clip(
            np.r_[
                s[:, 0],
                e[:, 0],
                e[:, 7],
                h[:, 0],
                release,
                first,
                last,
                a + horizon,
                b - horizon,
            ],
            a,
            b,
        )
    )
    dt = np.diff(grid)
    t = grid[:-1]
    k = np.searchsorted(e[:, 0], t, side="right")
    depth = np.searchsorted(s[:, 0], t, side="right") - np.searchsorted(
        e[:, 7], t, side="right"
    )
    gap = t < s[k, 0]
    after = gap & (depth < 12) & (t >= release[k]) & known[k]
    has_host = r["x"][k, 4] > 0
    # Time-weighted client spans from first token through response end.
    running = [
        cover(first[clients[:, 0] == j], last[clients[:, 0] == j], t) for j in range(2)
    ]
    cap = int(data["q0"][:, 1].max())
    assert max(x.max() for x in running) == cap
    arrays = {
        "active_per_D": dt * np.mean(running, axis=0),
        "at_cap_per_D": dt * np.mean(np.array(running) == cap, axis=0),
    }
    for label, roles, ranks in [
        ("P", ["P0"], range(8)),
        ("D", ["D0", "D1"], range(8)),
        ("head", ["P0"], [0]),
    ]:
        for typ in ("busy", "forward", "target"):
            arrays[label + "_" + typ] = np.mean(
                [intersect(z[f"{u}_{q}_{typ}"], grid) for u in roles for q in ranks],
                axis=0,
            )
    # PJRT duration boundaries are rounded differently in exported traces.
    # Verify each start and end instead of letting signed errors cancel.
    for j in range(8):
        y = z[f"P0_{j}_target"]
        x = np.column_stack((s[12:-12, j], e[12:-12, j]))
        match = np.searchsorted(y[:, 0], x[:, 0] - 2)
        assert np.all(np.diff(match) == 1) and abs(y[match] - x).max() <= 2
    assert abs(arrays["head_target"].sum() - dt[~gap].sum()) <= len(v) * 4
    rows = []
    for state, select in [
        ("all", depth >= 0),
        ("0", depth == 0),
        ("1-7", (depth > 0) & (depth < 8)),
        ("8-11", (depth >= 8) & (depth < 12)),
        ("12", depth == 12),
        ("gap", gap),
        ("gap_full", gap & (depth == 12)),
        ("gap_pre", gap & (depth < 12) & (t < release[k]) & known[k]),
        ("gap_unknown", gap & (depth < 12) & ~known[k]),
        ("gap_after_host", after & has_host),
        ("gap_after_no_host", after & ~has_host),
        ("inner", (t >= a + horizon) & (t < b - horizon)),
        ("inner_lt8", (t >= a + horizon) & (t < b - horizon) & (depth < 8)),
        ("inner_zero", (t >= a + horizon) & (t < b - horizon) & (depth == 0)),
    ]:
        rows.append(
            dict(
                run=n,
                state=state,
                wall_s=dt[select].sum() / 1e6,
                **{key + "_s": arr[select].sum() / 1e6 for key, arr in arrays.items()},
            )
        )
    for key in list(rows[0])[2:]:
        assert abs(rows[0][key] - sum(q[key] for q in rows[1:5])) < 1e-5
        assert abs(rows[5][key] - sum(q[key] for q in rows[6:11])) < 1e-5
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("stages", "rows", "mass", "clients", "cache", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("names", nargs="+")
    args = ap.parse_args()
    assert args.cache.is_dir() and args.out.is_dir()
    results = []
    for n in args.names:
        results.extend(analyze(n, args))
        print(n, "aligned", flush=True)
    with (args.out / "PP8_BUBBLE_DEVICE_JAN02.csv").open("w") as f:
        w = csv.DictWriter(f, list(results[0]), lineterminator="\n")
        w.writeheader()
        for row in results:
            w.writerow(
                {
                    k: round(v, 6) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )
