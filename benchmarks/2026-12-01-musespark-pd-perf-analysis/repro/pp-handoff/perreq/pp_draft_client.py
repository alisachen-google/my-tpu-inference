"""Static-clock sensitivity of client interactivity to long draft spans.

Use the full measured client profile. Only the intersection with each
request's post-TTFT time on the designated decoder is charged. A faster
span in this calculation cannot affect following arrivals or co-batching.
This is not a new performance point. No raw request information is printed.
"""

from pathlib import Path
import argparse
import json

import numpy as np
from phase_tail30 import cumulative, route_index
from pp_draft_neighbors import eligible
from target_mix import extract, p90
from turn_eviction import routes


def spans(x, cube, keep):
    starts = cube[:, :, 2].max(1)
    valid = np.flatnonzero(starts > 0)
    if not (np.diff(starts[valid]) > 0).all():
        raise ValueError("nonmonotone trace")
    cycles = x[keep]
    i = valid[np.searchsorted(starts[valid], np.rint(cycles[:, 0] * 1e6))]
    j = i + 1
    np.testing.assert_allclose(starts[i], cycles[:, 0] * 1e6, atol=0.1, rtol=0)
    np.testing.assert_allclose(
        starts[j] - starts[i], cycles[:, 1] * 1000, atol=0.1, rtol=0
    )
    left, right = cube[j, :, 0].max(1), cube[j, :, 1].max(1)
    np.testing.assert_allclose(right - left, cycles[:, 5] * 1000, atol=0.1, rtol=0)
    assert (left >= starts[i]).all() and (right <= starts[j]).all()
    return left, right


def overlap(left, right, edges, budget_ms):
    capped = np.minimum(right, left + budget_ms * 1000.0)
    us = np.diff(cumulative(capped, right, edges), axis=0)[0]
    assert (us >= -1e-4).all()
    return np.maximum(us, 0) * 1e-6


def analyze(name, args):
    source = Path("perreq", name + ".jsonl")
    turns, dropped = extract(source)
    client = json.loads(Path("stall", name + ".digest.json").read_text())
    assert not dropped and not client["output_error"] and len(turns) == client["good"]
    t = list(turns.values())
    assert abs(p90(t) - client["p90"]) < 0.011
    zero = min(r.start for r in t) // 86400 * 86400
    assert max(r.end for r in t) <= zero + 86400
    order = routes(source, args.routes / name / "router.log")
    roles = route_index(args.routes / name)
    w = np.array(
        [roles[order[r.start]["decision"]] if r.start in order else -1 for r in t]
    )
    gen = np.array([r.generation for r in t])
    out = np.array([r.output for r in t])
    rate = np.array([r.rate for r in t])
    use = (gen > 0) & (rate > 0) & (out > 1) & (w >= 0)
    use &= np.abs(gen * rate - (out - 1)) <= 0.01 * (out - 1)
    edges = (np.array([[r.start + r.ttft, r.end] for r in t]).T - zero) * 1e6
    savings = np.zeros((len(t), 4))
    count = 0
    for d in np.unique(w[use]):
        stem = name + ".decode" + (str(d + 1) if d else "")
        x, q = (
            np.load(args.path / (stem + ext), mmap_mode="r")
            for ext in [".cycle86.npy", ".queue87.npy"]
        )
        cube = np.load(args.ranks / (stem + ".rank29.npy"), mmap_mode="r")
        full, _ = eligible(x, q, 0, 86400, args.cap, 1)
        steady = (x[:, 2] == x[:, 3]) & (x[:, 1] < 100)
        active = (w == d) & use
        for k, mask in enumerate([full, steady, x[:, 1] < 100]):
            take = mask & (x[:, 5] > args.threshold)
            left, right = spans(x, cube, take)
            if k == 0:
                count += int(take.sum())
                savings[active, 0] = overlap(
                    left, right, edges[:, active], args.threshold
                )
            savings[active, k + 1] = overlap(left, right, edges[:, active], args.floor)
    assert (np.diff(savings, axis=1) >= -1e-6).all()
    rateable = rate > 0
    print(
        name,
        "measured",
        rateable.sum(),
        "usable",
        use.sum(),
        "full tails",
        count,
        "full touched",
        int((savings[:, 1] > 0).sum()),
    )

    def pct(r):
        return float(np.quantile(r[rateable], 0.1))

    print("measured p90", round(pct(rate), 4))
    for k, label in enumerate(
        ["full-to-threshold", "full-to-floor", "steady-to-floor", "all-to-floor"]
    ):
        cost = savings[:, k]
        ok = use & (cost < gen)
        result = []
        for f in (0.25, 0.5, 1):
            adjusted = rate.copy()
            adjusted[ok] = rate[ok] * gen[ok] / (gen[ok] - f * cost[ok])
            result.append(round(pct(adjusted), 4))
        print(
            label,
            "n",
            int((cost > 0).sum()),
            "reject",
            int((use & ~ok).sum()),
            "delta_s",
            round(float(cost[ok].sum()), 2),
            "p90",
            result,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("path", "ranks", "routes"):
        p.add_argument(key, type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--cap", type=int, default=4)
    p.add_argument("--threshold", type=float, default=4.0)
    p.add_argument("--floor", type=float, default=0.7)
    a = p.parse_args()
    if not 0 <= a.floor <= a.threshold:
        raise ValueError("invalid interpolation target")
    for name in a.names:
        analyze(name, a)
