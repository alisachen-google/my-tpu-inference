"""Joint fixed-work sensitivity, keeping P batches intact. No online throughput claims."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from cost_curve30 import linear
from pp_ratio_budget import curve

from pp_serve_events import run, stats, sticky
from pp_serve_grid import models
from pp_serve_pipeline import inputs, offered, propagate


def grid(need):
    yield (1.0, 12, 1.0, 1.0)
    for v in [need, 1.5]:
        for w in (12, 13, 16):
            yield (v, w, 1.0, 1.0)
            if w != 13:
                for gap, dev in [
                    (0.5, 1.0),
                    (0.0, 1.0),
                    (1.0, 0.95),
                    (1.0, 0.90),
                    (0.5, 0.95),
                    (0.5, 0.9),
                    (1.0, 0.8),
                ]:
                    yield (v, w, gap, dev)


def replay(x, w, table, side, cap, p, load, post, vr):
    c = offered(x, p, load, post)
    o = run(c, w, table, side, cap)
    data = stats(c, w, o)
    # The last timed batch may include an unresolved row finishing later.
    # Charge the larger of client completion and P pipeline completion.
    cost = max(data["tail_s"], p[-1])
    ratio = data["tail_s"] / cost
    target = linear(*vr, data["demand_at_p90"])
    return dict(
        post=post,
        cap=cap,
        p_end_s=p[-1],
        d_end_s=data["tail_s"],
        span_s=cost,
        p90=data["demand_at_p90"],
        ttft_p90_s=data["ttft_p90_s"],
        queue_p90_s=data["queue_p90_s"],
        full_pct=100 * data["full_share"],
        clip_pct=100 * data["clip_share"],
        total=data["fixed_total_per_chip"] * ratio,
        output=data["fixed_output_per_chip"] * ratio,
        target=target,
        margin_pct=100 * (data["fixed_total_per_chip"] * ratio / target - 1),
    )


def joint(a, n):
    x, w, cap, table = models(a.clients, a.cycles, n, a.names, "local")
    v, boot, unknown = inputs(a.stages, a.mass, a.rows, a.clients, n)
    ref = curve(a.root / "VR200_DEC19.csv")
    rate = np.quantile(x[x[:, 8] > 0, 8], 0.1)
    tpc = (x[:, 5] + x[:, 6]).sum() / x[:, 4].max() / 12
    need = linear(*ref, rate) / tpc * 4 / 3
    cases = list(grid(need))
    t = propagate(v, boot, cases)
    test = offered(x, t[:, 0], 1.0, "unchanged")
    np.testing.assert_allclose(test[:, 1:5], x[:, 1:5], rtol=0, atol=2.0e-6)
    y = sticky(x, 3)
    for j, (load_, window, gaps, device) in enumerate(cases):
        fields = dict(
            run=n,
            unresolved_batches=unknown,
            load=load_,
            basis="recovery"
            if load_ == need
            else "equal"
            if load_ == 1.5
            else "control",
            window=window,
            gaps=gaps,
            device=device,
        )
        if j == 0:
            original = replay(x, w, table, x[:, 0], cap, t[:, 0], 1.0, "unchanged", ref)
            assert abs(original["p90"] - rate) < 1e-4
            yield dict(**fields, replicas=2, **original)
        else:
            for k in [4, 5]:
                for post in ["rescaled", "eager", "unchanged"]:
                    result = replay(x, w, table, y, k, t[:, j], load_, post, ref)
                    yield dict(**fields, replicas=3, **result)


def main():
    ap = argparse.ArgumentParser()
    for k in ("root", "clients", "cycles", "stages", "mass", "rows"):
        ap.add_argument(k, type=Path)
    ap.add_argument("names", nargs="+")
    a = ap.parse_args()
    out = None
    for n in a.names:
        for row in joint(a, n):
            if out is None:
                out = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                out.writeheader()
            out.writerow(
                {
                    k: round(v, 7) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
